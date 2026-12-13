import csv
import os
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal

import requests
from agents import (
    AgentsException,
    ModelSettings,
    RunContextWrapper,
    Runner,
    function_tool,
)
from openai import APIError
from pydantic import BaseModel, Field

from .config_agente import PASTA_PROJETO, criar_agente
from .saida_estruturada_assincrona import RespostaAgente


class Previsao(BaseModel):
    probabilidade_churn: float = Field(ge=0, le=1, strict=True)
    classe_prevista: Literal["Yes", "No"]


@dataclass
class Consulta:
    cliente: dict
    trava: Lock = field(default_factory=Lock)
    chamadas: int = 0
    requisicoes: int = 0
    resposta: RespostaAgente | None = None
    previsao: Previsao | None = None


@function_tool
def consultar_churn(ctx: RunContextWrapper[Consulta]) -> RespostaAgente:
    """Consulta o risco de churn do cliente fornecido no contexto."""
    consulta = ctx.context
    with consulta.trava:
        consulta.chamadas += 1
        if consulta.resposta is None:
            consulta.resposta = solicitar_previsao(consulta)
        return consulta.resposta


def solicitar_previsao(consulta: Consulta) -> RespostaAgente:
    """Uma única requisição por consulta, inclusive em caso de falha"""
    consulta.requisicoes += 1
    try:
        resposta = requests.post(
            "http://127.0.0.1:8000/predict",
            json=consulta.cliente,
            timeout=5,
            allow_redirects=False,
        )
        resposta.raise_for_status()
        previsao = Previsao.model_validate_json(resposta.content)
        consulta.previsao = previsao
        texto = (
            f"Probabilidade de churn: {previsao.probabilidade_churn:.2%}. "
            f"Classe prevista: {previsao.classe_prevista}."
        )
    except requests.HTTPError as erro:
        if erro.response.status_code == 422:
            texto = "Previsão indisponível. Confira os dados do cliente."
        else:
            texto = "Erro no serviço de previsão. Tente novamente mais tarde."
    except requests.RequestException:
        texto = "Serviço de previsão indisponível. Tente novamente mais tarde."
    except ValueError:
        texto = "Resposta inválida do serviço. Solicite uma nova previsão."

    return RespostaAgente(coberta_pela_politica=False, orientacao=texto)


def criar_agente_api():
    return criar_agente().clone(
        instructions=(
            "Consulte consultar_churn para o cliente do contexto. "
            "Preserve a orientação retornada, inclusive em caso de erro. "
            "A previsão não é uma regra da política de cancelamento."
        ),
        tools=[consultar_churn],
        model_settings=ModelSettings(tool_choice="required"),
        tool_use_behavior="stop_on_first_tool",
    )


def carregar_cliente(cliente_id=None):
    caminho = PASTA_PROJETO / "dados" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    with caminho.open(encoding="utf-8") as arquivo:
        cliente = next(
            (linha for linha in csv.DictReader(arquivo)
             if cliente_id is None or linha["customerID"] == cliente_id),
            None,
        )
    if cliente is None:
        raise ValueError("Cliente não encontrado na base da TeleConnect.")
    del cliente["customerID"], cliente["Churn"]
    cliente["SeniorCitizen"] = int(cliente["SeniorCitizen"])
    cliente["tenure"] = int(cliente["tenure"])
    cliente["MonthlyCharges"] = float(cliente["MonthlyCharges"])
    total = cliente["TotalCharges"].strip()
    cliente["TotalCharges"] = float(total) if total else None
    return cliente


def main():
    cliente = carregar_cliente()

    agente = criar_agente_api()
    # Comparação limitada a duas rodadas para evitar repetições indefinidas
    inadequado = agente.clone(
        tool_use_behavior="run_llm_again", reset_tool_choice=False
    )
    for versao in (agente, inadequado):
        consulta = Consulta(cliente)
        print(f"\n{versao.tool_use_behavior} | tool_choice=required")
        try:
            Runner.run_sync(
                versao, "Qual o risco de churn?", context=consulta, max_turns=2
            )
            if consulta.resposta is not None:
                print(consulta.resposta.model_dump_json(indent=2))
            else:
                print("A execução terminou sem uma previsão estruturada.")
        except APIError as erro:
            mensagem = erro.message
            chave = os.getenv("GEMINI_API_KEY", "").strip()
            if chave:
                mensagem = mensagem.replace(chave, "[oculta]")
            print(f"Gemini ({type(erro).__name__}): {mensagem[:500]}")
        except AgentsException as erro:
            print(f"Execução interrompida: {type(erro).__name__}")
        print(f"Chamadas da ferramenta: {consulta.chamadas}")
        print(f"Requisições HTTP: {consulta.requisicoes}")


if __name__ == "__main__":
    main()
