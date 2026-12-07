"""
SAC (Soft Actor-Critic) con twin critic, reti target con soft update e temperatura alpha automatica.
Sul modello di CleanRL sac_continuous_action.py e di Spinning Up. Nomi come nella Scuola del SAC.
Lo scrivi tu, un livello alla volta (dall'8 al 14), seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 8 ... 14.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


# ===================================================================== LIVELLO 8: la memoria
class ReplayBuffer:
    """Memoria circolare di transizioni (o, a, r, o2, d)."""

    def __init__(self, obs_dim, act_dim, size=1_000_000):
        
        self.size, self.ptr, self.full = size, 0, False #definisce la dimensione massima, il puntatore per la prossmia riga da scrivere e se è pieno
        self.obs = np.zeros((size, obs_dim), dtype=np.float32) #definisce l'array per le osservazioni
        self.act = np.zeros((size, act_dim), dtype=np.float32) #definisce l'array per le azioni
        self.rew = np.zeros((size, 1), dtype=np.float32) #definisce l'array per le ricompense
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32) #definisce l'array per le prossime osservazioni
        self.done = np.zeros((size, 1), dtype=np.float32) #definisce l'array per i flag di fine episodio

    def add(self, o, a, r, o2, d):
        
        self.obs[self.ptr] = o #scrive l'osservazione corrente nella riga puntata da ptr
        self.act[self.ptr] = a #scrive l'azione corrente nella riga puntata da ptr
        self.rew[self.ptr] = r #scrive la ricompensa corrente nella riga puntata da ptr
        self.next_obs[self.ptr] = o2 #scrive la prossima osservazione nella riga puntata da ptr
        self.done[self.ptr] = d #scrive il flag di fine episodio nella riga puntata da ptr
        self.ptr +=1 #incrementa il puntatore per la prossima riga da scrivere
        
        if self.ptr == self.size: #se il puntatore raggiunge la dimensione massima, significa che la memoria è piena
            
            self.full = True #imposta il flag di memoria piena a True
            self.ptr = 0 #resetta il puntatore a 0 per sovrascrivere le vecchie transizioni ho finito di scrivere tutte le righe della memoria

    def __len__(self):
        
        return self.size if self.full else self.ptr #ritorna la dimensione della memoria se è piena, altrimenti ritorna il puntatore che indica quante righe sono state scritte
    
    def sample(self, batch_size):
        idx = np.random.randint(0, len(self), size=batch_size) #estrae un batch di indici casuali dalla memoria
        return tuple(torch.as_tensor(x[idx], dtype=torch.float32) for x in (self.obs, self.act, self.rew, self.next_obs, self.done)) #ritorna un tuple di tensori contenenti le transizioni campionate dalla memoria


# ===================================================================== LIVELLO 9: il critic
class QNet(nn.Module):
    """Critic: (o, a) -> Q(o, a), forma (B, 1)."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), #56 feature di input (osservazione + azione) -> 256 out feature, con funzione di attivazione ReLU
                                 nn.ReLU(),  #ReLU come funzione di attivazione 
                                 nn.Linear(hidden, hidden), #256 feature di input -> 256 out feature, con funzione di attivazione ReLU
                                 nn.ReLU(),  #ReLU come funzione di attivazione
                                 nn.Linear(hidden, 1)) #256 feature di input -> 1 out feature (Q-value)

    def forward(self, o, a):
        
           return self.net(torch.cat([o, a], dim=-1)) #concatena le osservazioni e le azioni lungo l'ultima dimensione e le passa attraverso la rete per ottenere il Q-value


# ===================================================================== LIVELLO 10: l'actor
class Actor(nn.Module):
    """Policy gaussiana schiacciata dalla tanh nel range dell'azione."""

    def __init__(self, obs_dim, act_dim, act_low, act_high, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()) #rete neurale con due layer nascosti da 256 neuroni e funzione di attivazione ReLU
        self.mu = nn.Linear(hidden, act_dim) #layer lineare per calcolare la media della distribuzione gaussiana delle azioni
        self.log_std = nn.Linear(hidden, act_dim) #layer lineare per calcolare il logaritmo della deviazione standard della distribuzione gaussiana delle azioni
        self.register_buffer("scale", torch.as_tensor((act_high - act_low) / 2.0, dtype=torch.float32)) #buffer per memorizzare la scala dell'azione
        self.register_buffer("bias", torch.as_tensor((act_high + act_low) / 2.0, dtype=torch.float32)) #buffer per memorizzare il bias dell'azione

    def forward(self, o):
        h = self.body(o) #  passa l'osservazione attraverso la rete neurale per ottenere le feature nascoste
        return self.mu(h), torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX) #  calcola la media e il logaritmo della deviazione standard della distribuzione gaussiana delle azioni, limitando il logaritmo della deviazione standard tra LOG_STD_MIN e LOG_STD_MAX

    def sample(self, o):
        mu, log_std = self(o) #Passa l'osservazione attraverso la rete neurale per ottenere la media e il logaritmo della deviazione standard della distribuzione gaussiana delle azioni
        normal = torch.distributions.Normal(mu, log_std.exp())
        u = normal.rsample() #Campiona un'azione dalla distribuzione gaussiana utilizzando il metodo rsample() per consentire il calcolo del gradiente
        y = torch.tanh(u) #Applica la funzione tanh all'azione campionata per schiacciarla nel range [-1, 1]
        a = y * self.scale + self.bias #Scala e trasla l'azione schiacciata per ottenere l'azione finale nel range dell'azione
        logp = normal.log_prob(u) - torch.log(self.scale * (1.0 - y.pow(2)) + 1e-6) #Calcola la log-probabilità dell'azione campionata, tenendo conto della trasformazione tanh e della scala dell'azione
        logp = logp.sum(dim=-1, keepdim=True) #Somma le log-probabilità lungo l'ultima dimensione per ottenere la log-probabilità totale dell'azione campionata
        a_det = torch.tanh(mu) * self.scale + self.bias #Calcola l'azione deterministica (senza rumore) utilizzando la media della distribuzione gaussiana, applicando la funzione tanh e scalando e traslando l'azione nel range dell'azione
        return a, logp, a_det


# ===================================================================== LIVELLO 11: l'agente
class SAC:
    def __init__(self, obs_dim, act_dim, act_low, act_high, gamma=0.99, rho=0.005,
                 lr_q=1e-3, lr_pi=3e-4, lr_alpha=1e-3, hidden=256, target_entropy=None, critic_loss="mse"):
        
        self.actor = Actor(obs_dim, act_dim, act_low, act_high, hidden) #Genera l'attore (policy) con le dimensioni dell'osservazione, dell'azione, i limiti dell'azione e il numero di neuroni nascosti
        self.q1 = QNet(obs_dim, act_dim, hidden) #Genera il primo critic (Q1) con le dimensioni dell'osservazione, dell'azione e il numero di neuroni nascosti
        self.q2 = QNet(obs_dim, act_dim, hidden)  #Genera il secondo critic (Q2) con le dimensioni dell'osservazione, dell'azione e il numero di neuroni nascosti
        self.q1_t = copy.deepcopy(self.q1) #rete target copiata dal primo critic (Q1) per stabilizzare l'addestramento
        self.q2_t = copy.deepcopy(self.q2) #rete target copiata dal secondo critic (Q2) per stabilizzare l'addestramento
        for p in list(self.q1_t.parameters()) + list(self.q2_t.parameters()): 
            p.requires_grad_(False)
            
        #OTTIMIZZATORI che cambiano i parameteri della rete neurale in base al gradiente calcolato durante il backpropagation
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr_q) #ottimizzatore per i critic (Q1 e Q2) con il learning rate lr_q
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_pi) #ottimizzatore per l'attore (policy) con il learning rate lr_pi
        self.log_alpha = torch.zeros(1, requires_grad=True) #parametro logaritmico della temperatura alpha, inizializzato a zero e con il gradiente abilitato per l'ottimizzazione
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr_alpha) #ottimizzatore per il parametro logaritmico della temperatura alpha con il learning rate lr_alpha
        self.target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy) #entropia target: di default -act_dim; t5 (6/12/2026) -3, perche' con gli esami la politica non arriva a -2 e alpha saliva senza fermarsi
        self.gamma, self.rho = gamma, rho #fattore di sconto per il calcolo del valore futuro e fattore di aggiornamento soft per le reti target
        self.loss_q_fn = F.smooth_l1_loss if critic_loss == "huber" else F.mse_loss #t5 (6/12/2026): Huber, quadratica sotto 1 e lineare sopra, perche' i passi enormi degli eventi non dominino la critica
        
        

    @property
    def alpha(self):
        return self.log_alpha.exp().item() #converte il parametro logaritmico della temperatura alpha in un valore scalare positivo utilizzando l'esponenziale e lo restituisce come float

    @torch.no_grad()
    def act(self, o, deterministic=False):
        
        o = torch.as_tensor(o, dtype=torch.float32).unsqueeze(0) #converte l'osservazione in un tensore PyTorch di tipo float32 e aggiunge una dimensione batch
        a, _, a_det = self.actor.sample(o) #campiona un'azione dall'attore (policy) utilizzando l'osservazione, ottenendo l'azione campionata, la log-probabilità e l'azione deterministica
        return (a_det if deterministic else a)[0].numpy() #RITORNA l'azione deterministica se deterministic è True, altrimenti ritorna l'azione campionata, convertita in un array NumPy

    # ================================================================= LIVELLO 12
    def aggiorna_critic(self, o, a, r, o2, d):
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(o2) #campiona un'azione dall'attore (policy) utilizzando la prossima osservazione, ottenendo l'azione campionata, la log-probabilità e l'azione deterministica
            v_next = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - self.alpha * logp2 #calcola il valore target per il critic utilizzando le reti target Q1_t e Q2_t, sottraendo la temperatura alpha moltiplicata per la log-probabilità dell'azione campionata
            y = r + self.gamma * (1.0 - d) * v_next  #calcola il target di aggiornamento per il critic utilizzando la ricompensa, il fattore di sconto gamma, il flag di fine episodio e il valore target calcolato in precedenza


        loss = self.loss_q_fn(self.q1(o, a), y) + self.loss_q_fn(self.q2(o, a), y) #Loss function error quadratico medio tra le stime dei critic Q1 e Q2 e il target y, sommando le due perdite per ottenere la perdita totale del critic
        self.q_opt.zero_grad() #azzera i gradienti accumulati negli ottimizzatori dei critic Q1 e Q2 prima del backpropagation
        loss.backward() #calcola i gradienti della perdita totale del critic rispetto ai parametri dei critic Q1 e Q2 utilizzando il backpropagation
        self.q_opt.step() #faccio uno step di ottimizzazione per aggiornare i parametri dei critic Q1 e Q2 in base ai gradienti calcolati
        return loss.item() #ritorna il valore della perdita totale del critic come float
    
    # ================================================================= LIVELLO 13
    def aggiorna_actor_e_alpha(self, o):
        a, logp, _ = self.actor.sample(o) #campiona un'azione dall'attore (policy) utilizzando l'osservazione, ottenendo l'azione campionata, la log-probabilità e l'azione deterministica
        q = torch.min(self.q1(o, a), self.q2(o, a)) #calcola il valore Q minimo tra le stime dei critic Q1 e Q2 per l'osservazione e l'azione campionata
        loss_pi = (self.alpha * logp - q).mean() #calcola la perdita dell'attore come la media della differenza tra la temperatura alpha moltiplicata per la log-probabilità dell'azione campionata e il valore Q minimo calcolato in precedenza
        self.pi_opt.zero_grad() #azzero i gradienti accumulati nell'ottimizzatore dell'attore prima del backpropagation
        loss_pi.backward() #faccio un passo di backpropagation per calcolare i gradienti della perdita dell'attore rispetto ai parametri dell'attore
        self.pi_opt.step() #faccio uno step di ottimizzazione per aggiornare i parametri dell'attore in base ai gradienti calcolati
        
    
        loss_alpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean() #perdita per l'aggiornamento della temperatura alpha, calcolata come la media della differenza tra il parametro logaritmico della temperatura alpha moltiplicato per la somma della log-probabilità dell'azione campionata (staccata dal grafo computazionale) e l'entropia target
        self.a_opt.zero_grad() #azzero i gradienti accumulati nell'ottimizzatore della temperatura alpha prima del backpropagation
        loss_alpha.backward() #faccio un passo di backpropagation per calcolare i gradienti della perdita della temperatura alpha rispetto al parametro logaritmico della temperatura alpha
        self.a_opt.step() #faccio uno step di ottimizzazione per aggiornare il parametro logaritmico della temperatura alpha in base ai gradienti calcolati
        return loss_pi.item(), self.alpha #ritorna il valore della perdita dell'attore e il valore corrente della temperatura alpha come float
    
    
 
    # ================================================================= LIVELLO 14
    @torch.no_grad()
    def aggiorna_target(self):
        
        for net, net_t in ((self.q1, self.q1_t), (self.q2, self.q2_t)): #aggiorno q target con soft update, per ogni coppia di reti (q1, q1_t) e (q2, q2_t)
            for p, p_t in zip(net.parameters(), net_t.parameters()):
                p_t.mul_(1.0 - self.rho).add_(self.rho * p)

    def update(self, buf, batch_size=256): 
        o, a, r, o2, d = buf.sample(batch_size) #prendo un batch di transizioni dalla memoria
        loss_q = self.aggiorna_critic(o, a, r, o2, d) #aggiorno i critic con le transizioni campionate e calcolo la perdita totale del critic
        loss_pi, alpha = self.aggiorna_actor_e_alpha(o) #aggiorno l'attore e la temperatura alpha con le transizioni campionate e calcolo la perdita dell'attore e il valore corrente della temperatura alpha
        self.aggiorna_target() #aggiorno le reti target dei critic con soft update
        return loss_q, loss_pi, alpha #ritorna i valori della perdita totale del critic, della perdita dell'attore e del valore corrente della temperatura alpha come float

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                        q1_t=self.q1_t.state_dict(), q2_t=self.q2_t.state_dict(), log_alpha=self.log_alpha.detach()),
                   path)

    def load(self, path):
        sd = torch.load(path)
        self.actor.load_state_dict(sd["actor"])
        for k in ("q1", "q2", "q1_t", "q2_t"):
            getattr(self, k).load_state_dict(sd[k])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"])
