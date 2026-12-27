from src.value import Value
import random

class Neuron:
    def __init__(self, nin):
        self.weights = [Value(random.uniform(-1, 1), label=f"w{i + 1}") for i in range(nin)]
        self.b = Value(random.uniform(-1, 1), label='b')
        
    def __call__(self, inputs):
        xs = [x if isinstance(x, Value) else Value(x, label=f"x{i + 1}") for i, x in enumerate(inputs)]
        summation = sum((w * x for w, x in zip(self.weights, xs)), self.b)
        
        return summation.tanh()
    
    def parameters(self):
        return self.weights + [self.b]
    
class Layer:
    def __init__(self, nin, nouts):
        self.neurons = [Neuron(nin) for _ in range(nouts)]
        
    def __call__(self, inputs):
        return [n(inputs) for n in self.neurons]
    
    def parameters(self):
        params = []
        
        for n in self.neurons:
            params += n.parameters() 

        return params
    
class MLP:
    def __init__(self, nin, layers=[]):
        self.layers = [Layer(nin, layers[0])] + [Layer(layers[i - 1], layers[i]) for i in range(1, len(layers))]
        
    def __call__(self, inputs):
        layer_inputs = inputs
        
        for layer in self.layers:
            layer_inputs = layer(layer_inputs)
        
        return layer_inputs
    
    def parameters(self):
        params = []
        
        for l in self.layers:
            params += l.parameters()
            
        return params
        