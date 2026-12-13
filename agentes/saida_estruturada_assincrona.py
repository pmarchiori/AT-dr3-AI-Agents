import asyncio

from agents import Runner
from pydantic import BaseModel, ConfigDict, Field

from .config_agente import criar_agente


class RespostaAgente(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    coberta_pela_politica: bool
    orientacao: str = Field(min_length=1)


async def main():
    agente_base = criar_agente()
    agente = agente_base.clone(
        output_type=RespostaAgente,
        instructions=agente_base.instructions + """
        Em coberta_pela_politica, indique se a política aborda a pergunta.
        Em orientacao, responda ao cliente ou informe que a política
        não cobre o assunto.
        """,
    )

    perguntas = [
        "Posso cancelar meu contrato mensal sem multa?",
        "Contratei um plano anual há 5 dias. Pago multa se cancelar hoje?",
        "Qual é o prazo de instalação da internet?",
    ]

    resultados = await asyncio.gather(
        *(Runner.run(agente, pergunta) for pergunta in perguntas),
        return_exceptions=True,
    )

    for pergunta, resultado in zip(perguntas, resultados):
        print(f"\nPergunta: {pergunta}")
        if isinstance(resultado, Exception):
            print(f"Falha na consulta: {type(resultado).__name__}")
            continue
        print(resultado.final_output.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
