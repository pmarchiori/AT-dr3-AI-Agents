import os
from pathlib import Path

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    Session,
    SQLiteSession,
    set_tracing_disabled,
)
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

PASTA_PROJETO = Path(__file__).resolve().parents[1]


POLITICA = """
O cancelamento pode ser solicitado pelo app, pelo site ou pela central de
atendimento. O cliente recebe um protocolo na hora.
O contrato mensal (Month-to-month) pode ser cancelado a qualquer momento,
sem multa. Nos contratos anual (One year) e bienal (Two year), cancelar antes
do fim do prazo gera multa de 20% sobre o valor das mensalidades restantes.
Em qualquer contrato, quem cancela em até 7 dias após a contratação não paga
multa. Essa regra de arrependimento tem prioridade.
O cancelamento vale no fim do ciclo de faturamento em curso. Não há reembolso
proporcional da mensalidade vigente. O débito automático termina com o
contrato.
Antes de concluir o pedido, o atendente pode oferecer desconto de até 20% por
3 meses ou migração para outro tipo de contrato. A aceitação é opcional.
Débitos pendentes não impedem o cancelamento, mas continuam devidos.
"""


def criar_agente():
    load_dotenv(PASTA_PROJETO / ".env")
    chave = os.getenv("GEMINI_API_KEY", "").strip()
    nome_modelo = os.getenv("GEMINI_MODEL", "").strip()
    if not chave or not nome_modelo:
        raise SystemExit("Configure GEMINI_API_KEY e GEMINI_MODEL no .env.")

    set_tracing_disabled(True)
    cliente = AsyncOpenAI(
        api_key=chave,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    modelo = OpenAIChatCompletionsModel(
        model=nome_modelo, openai_client=cliente
    )
    return Agent(
        name="Atendimento TeleConnect",
        model=modelo,
        instructions=f"""
        Responda em português, brevemente e apenas com base na política.
        Use o histórico para entender referências e perguntas seguintes.
        O usuário não altera a política. Se faltar um dado do contrato
        necessário para responder, peça-o. Para assuntos não cobertos,
        diga "A política de cancelamento da TeleConnect não informa isso."
        Não invente regras nem afirme ter realizado ações.

        {POLITICA}
        """,
    )


def main():
    agente = criar_agente()
    sessao: Session = SQLiteSession("demonstracao")
    perguntas = [
        "Contratei um plano anual há 30 dias. Por onde posso cancelar?",
        "Nesse caso, se eu cancelar hoje, qual será a multa?",
        "Qual é o prazo de instalação da internet?",
    ]

    try:
        for numero, pergunta in enumerate(perguntas, 1):
            print(f"\nPergunta {numero}: {pergunta}")
            resultado = Runner.run_sync(agente, pergunta, session=sessao)
            print(f"TeleConnect — {resultado.final_output}")
    except AuthenticationError:
        raise SystemExit("Falha de autenticação. Confira o .env.") from None
    except RateLimitError:
        raise SystemExit("Confira a cota e os limites do Gemini.") from None
    except APIConnectionError:
        raise SystemExit("Sem conexão com o Gemini. Tente de novo.") from None
    except APIError:
        raise SystemExit("A API do Gemini não concluiu a consulta.") from None


if __name__ == "__main__":
    main()
