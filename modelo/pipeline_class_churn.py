from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


PASTA_MODELO = Path(__file__).resolve().parent


if __name__ == "__main__":
    dados = PASTA_MODELO.parent / "dados"
    arquivo = dados / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(arquivo)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numericas = ["tenure", "MonthlyCharges", "TotalCharges"]
    categoricas = X_train.columns.drop(numericas)

    pipeline_num = Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("escala", StandardScaler())
    ])

    preprocessador = ColumnTransformer([
        ("num", pipeline_num, numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas)
    ])

    preparo = clone(preprocessador)
    conversao = FunctionTransformer(
        pd.DataFrame.apply, kw_args={"func": pd.to_numeric, "errors": "coerce"}
    )
    preparo.set_params(num=Pipeline([
        ("conversao", conversao),
        *clone(pipeline_num).steps
    ]))

    pipeline = Pipeline([
        ("preprocessamento", preparo),
        ("classificador", LogisticRegression(max_iter=1000, random_state=42))
    ])

    parametros = {
        "classificador__alpha": [100, 10, 1, 0.1],
        "classificador__class_weight": [None, "balanced"]
    }

    busca = GridSearchCV(
        pipeline, parametros, cv=5,
        scoring=make_scorer(f1_score, pos_label="Yes")
    )
    busca.fit(X_train, y_train)
    pipeline_final = busca.best_estimator_

    print("Melhores parâmetros", busca.best_params_)
    print(
        "F1 médio da classe Yes na validação cruzada = "
        f"{busca.best_score_:.4f}"
    )

    joblib.dump(pipeline_final, PASTA_MODELO / "pipeline.joblib")
    print("Pipeline treinado salvo em modelo/pipeline.joblib")
