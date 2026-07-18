"""Multinomial logistic regression. Linear baseline; scaled inputs."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def build():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, random_state=0))
