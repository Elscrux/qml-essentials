import qml_essentials.jaqsi as js
import qml_essentials.operations as op

def circuit():
    op.H(wires=0)
    op.CX(wires=[0, 1])

obs = [op.PauliZ(wires=0), op.PauliZ(wires=1)]

jss = js.Script(circuit)
result = jss.execute(type="probs", obs=obs)

print(result)
