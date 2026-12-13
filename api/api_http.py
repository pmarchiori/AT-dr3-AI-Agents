from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

PASTA_PROJETO = Path(__file__).resolve().parents[1]
pipeline = joblib.load(PASTA_PROJETO / "modelo" / "pipeline.joblib")
SimNao = Literal["Yes", "No"]
Servico = Literal["Yes", "No", "No internet service"]


class Cliente(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: SimNao
    Dependents: SimNao
    tenure: int = Field(ge=0)
    PhoneService: SimNao
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Servico
    OnlineBackup: Servico
    DeviceProtection: Servico
    TechSupport: Servico
    StreamingTV: Servico
    StreamingMovies: Servico
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: SimNao
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)


async def predict(request):
    try:
        cliente = Cliente.model_validate_json(await request.body())
    except ValidationError as erro:
        campos = [item["loc"] for item in erro.errors()]
        return JSONResponse({"erro": "Dados inválidos", "campos": campos}, 422)

    dados = pd.DataFrame([cliente.model_dump()])
    probabilidades = pipeline.predict_proba(dados)[0]
    indice = list(pipeline.classes_).index("Yes")
    return JSONResponse({
        "probabilidade_churn": float(probabilidades[indice]),
        "classe_prevista": str(pipeline.classes_[probabilidades.argmax()]),
    })


app = Starlette(routes=[Route("/predict", predict, methods=["POST"])])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
