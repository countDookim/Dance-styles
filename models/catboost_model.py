from catboost import CatBoostClassifier

def build():
    return CatBoostClassifier(iterations=400, depth=6, learning_rate=0.05,
                              loss_function="MultiClass", random_seed=0,
                              verbose=False)
