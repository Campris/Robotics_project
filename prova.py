from tissue import Tissue, Stiffness_map
print(Tissue().stiff)
t = Tissue(stiff=Stiffness_map(485.0, 810.0))
print(t.stiff, t.k_eq)