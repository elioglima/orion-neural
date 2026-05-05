from __future__ import annotations

import json
from pathlib import Path


def line(inp: str, out: str) -> str:
    return json.dumps(
        {"input": inp, "output": out, "approved": True, "language": "pt-BR"},
        ensure_ascii=False,
    )


def load_pairs_from_repo_jsonl(relative_path: str) -> list[tuple[str, str]]:
    root = Path(__file__).resolve().parents[1]
    path = root / relative_path
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            pairs.append((str(row["input"]), str(row["output"])))
    return pairs


TOPICS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "healthWellnessBasicsMass.jsonl",
        [
            ("O que é hidratação adequada?", "Beber água regularmente ao longo do dia, ajustando ao calor e actividade física."),
            ("O que é sono de qualidade?", "Dormir tempo suficiente com rotina regular, ambiente escuro e poucos ecrãs antes de deitar."),
            ("O que é atividade física moderada?", "Exercício que acelera a respiração mas ainda permite conversar, como caminhada rápida."),
            ("O que é vacinação?", "Imunização que prepara o sistema imunitário contra doenças específicas."),
            ("O que é higiene das mãos?", "Lavar com água e sabão para reduzir infeções respiratórias e digestivas."),
            ("O que é pressão arterial?", "Força do sangue nas artérias; valores muito altos pedem acompanhamento médico."),
            ("O que é glicemia?", "Nível de açúcar no sangue; importante no controlo da diabetes."),
            ("O que é estresse crónico?", "Tensão prolongada que pode afectar sono, humor e saúde física."),
            ("O que é mindfulness?", "Atenção plena ao momento presente, muitas vezes com respiração guiada."),
            ("O que é primeira consulta de rotina?", "Avaliação periódica com profissional de saúde mesmo sem sintomas."),
        ],
    ),
    (
        "personalFinanceBasicsMass.jsonl",
        [
            ("O que é orçamento pessoal?", "Plano que compara rendimentos com despesas para equilibrar contas."),
            ("O que é fundo de emergência?", "Reserva em dinheiro para imprevistos, tipicamente vários meses de despesas."),
            ("O que é juro composto?", "Juros calculados sobre capital e juros acumulados, acelerando o crescimento."),
            ("O que é inflação?", "Subida generalizada dos preços que reduz o poder de compra."),
            ("O que é dívida de cartão?", "Saldo não pago que gera juros elevados se não for liquidado."),
            ("O que é diversificação?", "Espalhar investimentos para reduzir risco concentrado."),
            ("O que é score de crédito?", "Indicador usado por instituições para avaliar risco de empréstimo."),
            ("O que é imposto sobre rendimento?", "Tributo sobre ganhos, com regras que variam por país e faixa."),
            ("O que é poupar automaticamente?", "Transferir uma percentagem fixa logo após receber o salário."),
            ("O que é meta financeira SMART?", "Objectivo específico, mensurável, atingível, relevante e com prazo."),
        ],
    ),
    (
        "brazilHistoryBasicsMass.jsonl",
        load_pairs_from_repo_jsonl("storage/datasets/approved/brazilHistoryBasicsMass.jsonl"),
    ),
    (
        "geographyClimateBasicsMass.jsonl",
        [
            ("O que é latitude?", "Distância norte ou sul do equador, medida em graus."),
            ("O que é longitude?", "Distância leste ou oeste do meridiano de referência."),
            ("O que é clima tropical?", "Altas temperaturas médias com estação seca e chuvosa marcadas."),
            ("O que é bioma?", "Conjunto de vida e clima numa grande região, como Amazónia ou Cerrado."),
            ("O que é curso de um rio?", "Trajecto desde a nascente até a foz."),
            ("O que é placa tectónica?", "Fragmento da crosta terrestre em movimento lento."),
            ("O que é efeito estufa natural?", "Gases retêm calor tornando a Terra habitável."),
            ("O que é maré?", "Subida e descida do nível do mar por influência lunar e solar."),
            ("O que é relevo?", "Formas da superfície: montanhas, planícies, planaltos."),
            ("O que é fuso horário?", "Divisão da Terra em faixas de hora local."),
        ],
    ),
    (
        "humanBiologyBasicsMass.jsonl",
        [
            ("O que é célula?", "Unidade básica dos seres vivos com membrana e material genético."),
            ("O que é DNA?", "Molécula que guarda instruções hereditárias."),
            ("O que é sistema circulatório?", "Coração, vasos e sangue que transportam oxigénio e nutrientes."),
            ("O que é sistema respiratório?", "Pulmões e vias aéreas trocam oxigénio e dióxido de carbono."),
            ("O que é sistema digestivo?", "Transforma alimentos em nutrientes absorvíveis."),
            ("O que é sistema nervoso?", "Cérebro, medula e nervos coordenam sensação e movimento."),
            ("O que é sistema imunitário?", "Defende o organismo contra agentes estranhos."),
            ("O que é hormona?", "Sinal químico que regula funções à distância."),
            ("O que é homeostase?", "Manutenção do equilíbrio interno do corpo."),
            ("O que é fotossíntese nas plantas?", "Plantas produzem açúcares a partir de luz, água e CO2."),
        ],
    ),
    (
        "everydayScienceBasicsMass.jsonl",
        [
            ("Por que o gelo flutua?", "A água sólida é menos densa que a líquida devido à estrutura cristalina."),
            ("O que é condensação?", "Vapor de água passa a líquido ao perder calor."),
            ("O que é condutividade eléctrica?", "Capacidade de um material de transportar corrente eléctrica."),
            ("O que é acidez do pH?", "Escala que mede se uma solução é ácida, neutra ou básica."),
            ("O que é velocidade média?", "Distância total dividida pelo tempo total."),
            ("O que é energia cinética?", "Energia associada ao movimento de um corpo."),
            ("O que é energia potencial?", "Energia armazenada por posição ou estado."),
            ("O que é som?", "Onda mecânica que se propaga num meio material."),
            ("O que é luz?", "Radiação electromagnética visível pelo olho humano."),
            ("O que é magnetismo?", "Força associada a polos norte e sul em certos materiais."),
        ],
    ),
    (
        "studySkillsBasicsMass.jsonl",
        [
            ("O que é técnica Pomodoro?", "Blocos de foco com pausas curtas para manter concentração."),
            ("O que é mapa mental?", "Diagrama que liga ideias centrais a ramificações."),
            ("O que é repetição espaçada?", "Rever material em intervalos crescentes para fixar memória."),
            ("O que é leitura activa?", "Fazer perguntas e resumir enquanto se lê."),
            ("O que é planeamento semanal?", "Distribuir matérias e tarefas pelos dias com metas realistas."),
            ("O que é grupo de estudo?", "Trocar explicações e testar conhecimento com pares."),
            ("O que é sono antes de prova?", "Descanso melhora consolidação de memória."),
            ("O que é eliminar distrações?", "Telemóvel longe e ambiente silencioso durante o foco."),
            ("O que é autoavaliação?", "Resolver exercícios sem consulta para medir domínio."),
            ("O que é metas por sessão?", "Definir um resultado concreto antes de começar a estudar."),
        ],
    ),
    (
        "workplaceSoftSkillsMass.jsonl",
        [
            ("O que é comunicação clara?", "Mensagens objectivas, contexto e confirmação de entendimento."),
            ("O que é feedback construtivo?", "Observação específica com sugestão de melhoria."),
            ("O que é trabalho em equipa?", "Coordenar esforços partilhando responsabilidades."),
            ("O que é inteligência emocional?", "Reconhecer e gerir emoções próprias e alheias."),
            ("O que é gestão de tempo no trabalho?", "Priorizar tarefas e evitar adiar o essencial."),
            ("O que é adaptabilidade?", "Ajustar-se a mudanças de ferramentas, equipa ou prioridades."),
            ("O que é resolução de conflitos?", "Ouvir partes e negociar soluções aceitáveis."),
            ("O que é empatia profissional?", "Considerar perspectiva do colega ou cliente."),
            ("O que é accountability?", "Assumir entregas e comunicar bloqueios cedo."),
            ("O que é networking?", "Construir relações profissionais úteis com ética."),
        ],
    ),
    (
        "sustainabilityBasicsMass.jsonl",
        [
            ("O que é pegada de carbono?", "Estimativa de gases com efeito estufa associados a actividades."),
            ("O que é energia renovável?", "Solar, eólica, hidráulica e outras fontes naturalmente repostas."),
            ("O que é reciclagem?", "Reprocessar materiais para reduzir lixo e extração de recursos."),
            ("O que é consumo consciente?", "Comprar só o necessário e preferir durável e reparável."),
            ("O que é poluição plástica?", "Acúmulo de plásticos em solos e oceanos com impacto na vida."),
            ("O que é biodiversidade?", "Variedade de espécies e ecossistemas na Terra."),
            ("O que é desmatamento?", "Remoção de floresta com perda de habitat e carbono."),
            ("O que é economia circular?", "Desenhar produtos para reutilizar, reparar e reciclar."),
            ("O que é transporte sustentável?", "Priorizar caminhada, bicicleta e transportes colectivos."),
            ("O que é aquecimento global?", "Tendência de aumento da temperatura média global."),
        ],
    ),
    (
        "cookingNutritionBasicsMass.jsonl",
        [
            ("O que é dieta equilibrada?", "Combinar variedade de grupos alimentares em porções adequadas."),
            ("O que são macronutrientes?", "Carboidratos, proteínas e gorduras com funções energéticas e estruturais."),
            ("O que são micronutrientes?", "Vitaminas e minerais necessários em pequenas quantidades."),
            ("O que é hidratação na cozinha?", "Beber água e incluir sopas e frutas com água."),
            ("O que é validade de alimentos?", "Datas e sinais de deterioração guiam o consumo seguro."),
            ("O que é contaminação cruzada?", "Evitar misturar superfícies de cru e cozido."),
            ("O que é temperatura segura?", "Cozinhar carnes até temperaturas que eliminam microrganismos perigosos."),
            ("O que é reduzir sal?", "Usar ervas e especiarias para sabor com menos sódio."),
            ("O que é refeição preparada em casa?", "Mais controlo de ingredientes e porções."),
            ("O que é lento cozinhado?", "Cozinhar em lume baixo por tempo longo para texturas tenras."),
        ],
    ),
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pending = root / "storage" / "datasets" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    for filename, pairs in TOPICS:
        path = pending / filename
        path.write_text("\n".join(line(a, b) for a, b in pairs) + "\n", encoding="utf-8")
        print(f"{filename}: {len(pairs)}")


if __name__ == "__main__":
    main()
