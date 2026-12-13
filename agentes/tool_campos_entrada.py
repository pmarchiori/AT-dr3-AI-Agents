import asyncio
from typing import Literal

from agents import Runner, function_tool
from pydantic import BaseModel, ConfigDict, Field

from .config_agente import criar_agente
from .saida_estruturada_assincrona import RespostaAgente


class DadosCliente(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    contrato: Literal["Month-to-month", "One year", "Two year"]
    meses_como_cliente: int = Field(ge=0)


class RespostaComRisco(RespostaAgente):
    risco_simulado: Literal["baixo", "médio", "alto"] | None = None
    justificativa_risco: str | None = None


@function_tool
def simular_churn(cliente: DadosCliente) -> dict[str, str]:
    """Simula o risco usando o contrato e os meses de vínculo com a empresa"""
    mensal = cliente.contrato == "Month-to-month"
    recente = cliente.meses_como_cliente < 12

    # Cada condição soma um ponto de risco
    risco = ("baixo", "médio", "alto")[int(mensal) + int(recente)]
    contrato = "mensal" if mensal else "anual ou bienal"
    tempo = "menos de 12 meses" if recente else "12 meses ou mais"
    return {
        "risco_simulado": risco,
        "justificativa_risco": f"Contrato {contrato} e vínculo de {tempo}.",
    }


def criar_agente_com_ferramenta():
    base = criar_agente()
    return base.clone(
        tools=[simular_churn],
        output_type=RespostaComRisco,
        instructions=base.instructions + """
        Para dúvidas sobre cancelamento, siga a política acima. Marque
        coberta_pela_politica conforme a política cubra ou não a pergunta.
        Escreva a resposta em orientacao.

        Além da política, você pode simular churn. Para pedidos apenas de
        risco, use coberta_pela_politica=false. Chame simular_churn somente
        se o usuário pedir uma previsão e informar contrato e tempo como
        cliente. Converta mensal, anual e bienal para Month-to-month,
        One year e Two year. Não confunda duração do contrato com tempo
        como cliente. Se faltar um dado, peça-o sem inventar valores.
        Copie os dois campos de risco da ferramenta e explique em orientacao
        que é uma simulação. Sem resultado da ferramenta, ambos ficam null.
        """,
    )


async def main():
    agente = criar_agente_com_ferramenta()
    perguntas = [
        "Sou cliente há 4 meses e tenho contrato mensal. "
        "Qual meu risco de churn?",
        "Posso cancelar um contrato mensal sem multa?",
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
