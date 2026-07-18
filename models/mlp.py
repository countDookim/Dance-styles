"""Small MLP. Scaled inputs matter here more than anywhere."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

def build():
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32),
                                       max_iter=1000, random_state=0))
