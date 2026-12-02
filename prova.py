from tissue import Tissue, StiffnessMap
print(Tissue().stiff)
t = Tissue(stiff=StiffnessMap(485.0, 810.0))
print(t.stiff, t.k_eq)