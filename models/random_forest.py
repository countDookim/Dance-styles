"""RandomForest on all features - the reference model later phases prune against."""
from sklearn.ensemble import RandomForestClassifier

def build():
    return RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1)
