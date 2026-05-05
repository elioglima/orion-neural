from __future__ import annotations

import json
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def write_jsonl(stem: str, pairs: list[tuple[str, str]]) -> None:
    out_dir = repo_root() / "storage" / "datasets" / "pending"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for inp, out in pairs:
            row = {"input": inp, "output": out, "approved": True, "language": "pt-BR"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    topics: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "subjectMassGeography",
            [
                ("Qual é o maior oceano da Terra?", "O Oceano Pacífico é o maior em área."),
                ("Onde fica o deserto do Saara?", "O Saara ocupa grande parte do norte da África."),
                ("O que é um meridiano?", "Meridiano é linha de longitude que vai do polo ao polo."),
                ("Cite um país sem litoral na América do Sul.", "A Bolívia é um exemplo de país sem litoral na América do Sul."),
            ],
        ),
        (
            "subjectMassWildlife",
            [
                ("Qual animal é o maior mamífero terrestre?", "O elefante africano é o maior mamífero terrestre."),
                ("O que comem pandas-gigantes?", "Pandas-gigantes alimentam-se principalmente de bambu."),
                ("Para que servem as listras da zebra?", "As listras podem ajudar em camuflagem e reconhecimento social."),
                ("Onde vivem os cangurus?", "Cangurus são nativos da Austrália e regiões próximas."),
            ],
        ),
        (
            "subjectMassMarineLife",
            [
                ("O que são corais?", "Corais são animais coloniais que formam recifes calcários."),
                ("Qual mamífero respira ar na superfície?", "Baleias e golfinhos respiram ar na superfície."),
                ("O que é plancton?", "Plancton é conjunto de organismos microscópicos à deriva na água."),
                ("Cite um peixe de água profunda.", "O peixe-lanterna habita zonas abissais com bioluminescência."),
            ],
        ),
        (
            "subjectMassBotany",
            [
                ("O que é fotossíntese?", "Fotossíntese converte luz em energia química nas plantas."),
                ("Qual parte da planta absorve água?", "As raízes absorvem água e sais minerais."),
                ("O que são xilema e floema?", "Xilema transporta água; floema transporta seiva elaborada."),
                ("Defina polinização.", "Polinização é transferência de pólen para fecundação das flores."),
            ],
        ),
        (
            "subjectMassCookingBasics",
            [
                ("Para que serve escaldar tomates?", "Escaldar facilita remover a pele dos tomates."),
                ("O que é um sofrito?", "Sofrito é refogado aromático base de cebola, alho e tomate."),
                ("Qual temperatura segura para frango cozido?", "Carne de aves deve atingir cerca de 74 °C no ponto mais frio."),
                ("O que é maillard?", "Reação de Maillard doura e desenvolve sabor em alimentos aquecidos."),
            ],
        ),
        (
            "subjectMassOlympicSports",
            [
                ("Quantos anéis tem o símbolo olímpico?", "O símbolo tem cinco anéis entrelaçados."),
                ("O que é revezamento 4x100 metros?", "Quatro atletas correm 100 m cada com bastão."),
                ("Onde foram os Jogos de 2016?", "Rio de Janeiro sediou os Jogos Olímpicos de 2016."),
                ("Cite um esporte de inverno.", "O bobsleigh é um esporte olímpico de inverno."),
            ],
        ),
        (
            "subjectMassFootballRules",
            [
                ("Quanto tempo dura um tempo oficial?", "Cada tempo tem 45 minutos mais acréscimos."),
                ("O que é impedimento?", "Impedimento limita posição adiantada do atacante na jogada."),
                ("Quantos jogadores por equipe em campo?", "Onze jogadores por equipe em campo."),
                ("O que é escanteio?", "Escanteio reinicia após bola sair pela linha de fundo defensora."),
            ],
        ),
        (
            "subjectMassMusicTheory",
            [
                ("O que é uma escala maior?", "Escala maior segue padrão de tons e semitons W-W-H-W-W-W-H."),
                ("Defina compasso 4/4.", "Quatro batidas por compasso com semínima como unidade."),
                ("O que é um acorde menor?", "Acorde menor tem terça menor sobre a fundamental."),
                ("Para que serve a clave de fá?", "Clave de fá indica notas graves em partituras."),
            ],
        ),
        (
            "subjectMassFilmGenres",
            [
                ("O que caracteriza film noir?", "Noir usa luz contrastada e narrativas cínicas ou fatais."),
                ("Defina documentário.", "Documentário representa a realidade com intenção informativa."),
                ("O que é animação stop motion?", "Stop motion fotografa modelos quadro a quadro."),
                ("Cite um subgênero de ficção científica.", "Cyberpunk mistura alta tecnologia e decadência urbana."),
            ],
        ),
        (
            "subjectMassLiteratureForms",
            [
                ("O que é uma soneto?", "Soneto é poema fixo de catorze versos com rimas reguladas."),
                ("Defina narrador em primeira pessoa.", "Narrador usa eu e participa como personagem."),
                ("O que é metáfora?", "Metáfora compara termos por analogia sem conectivo explícito."),
                ("Explique trama e subplot.", "Trama principal guia a história; subplot acompanha linha secundária."),
            ],
        ),
        (
            "subjectMassArithmetic",
            [
                ("Quanto é sete vezes oito?", "Sete vezes oito é cinquenta e seis."),
                ("O que é MMC?", "MMC é menor múltiplo comum de dois ou mais inteiros."),
                ("Defina número primo.", "Primo tem exatamente dois divisores positivos."),
                ("Como calcular média simples?", "Some os valores e divida pela quantidade."),
            ],
        ),
        (
            "subjectMassClassicalMechanics",
            [
                ("Primeira lei de Newton resume-se como?", "Corpo permanece em repouso ou MRU sem força resultante."),
                ("O que é aceleração?", "Aceleração é variação da velocidade no tempo."),
                ("Defina trabalho em física.", "Trabalho é força vezes deslocamento na direção da força."),
                ("O que conserva um pêndulo ideal sem atrito?", "Energia mecânica total se conserva."),
            ],
        ),
        (
            "subjectMassChemistryBasics",
            [
                ("O que é um átomo?", "Átomo é unidade com núcleo e elétrons ao redor."),
                ("Defina ligação covalente.", "Ligação covalente compartilha elétrons entre átomos."),
                ("O que é pH?", "pH mede acidez ou basicidade da solução."),
                ("O que significa H2O?", "H2O é molécula de água com dois hidrogênios e um oxigênio."),
            ],
        ),
        (
            "subjectMassCellBiology",
            [
                ("O que é mitose?", "Mitose divide núcleo para células filhas com mesmo genoma."),
                ("Função do ribossomo?", "Ribossomos sintetizam proteínas."),
                ("O que é membrana plasmática?", "Barreira seletiva que envolve a célula."),
                ("Onde ocorre respiração aeróbica nas eucariotas?", "Mitocôndrias produzem ATP aeróbico."),
            ],
        ),
        (
            "subjectMassAstronomy",
            [
                ("O que é uma estrela?", "Estrela é esfera de plasma em fusão nuclear."),
                ("Defina ano-luz.", "Ano-luz é distância que a luz percorre em um ano."),
                ("O que é buraco negro?", "Região com gravidade tão forte que a luz não escapa."),
                ("Nome do nosso satélite natural.", "A Lua é o satélite natural da Terra."),
            ],
        ),
        (
            "subjectMassAncientHistory",
            [
                ("Quem foi Alexandre, o Grande?", "Conquistador macedônio que expandiu império no século IV a.C."),
                ("O que eram as pirâmides do Egito?", "Monumentos funerários faraônicos gigantescos."),
                ("Onde ficava Roma Antiga?", "Roma cresceu na península Itálica."),
                ("O que foi a Pax Romana?", "Período de relativa estabilidade no império romano."),
            ],
        ),
        (
            "subjectMassModernHistory",
            [
                ("Quando começou a Primeira Guerra Mundial?", "Eclodiu em 1914 após crise nos Bálcãs."),
                ("O que foi o Tratado de Versalhes?", "Tratado de paz após a Primeira Guerra Mundial."),
                ("O que foi a Guerra Fria?", "Tensão geopolítica entre blocos liderados por EUA e URSS."),
                ("Quando caiu o Muro de Berlim?", "O muro caiu em 1989, símbolo do fim da divisão alemã."),
            ],
        ),
        (
            "subjectMassEthics",
            [
                ("O que é utilitarismo?", "Teoria que avalia ações pelas consequências para o bem geral."),
                ("Defina deontologia.", "Deontologia foca deveres e regras independentes de resultados."),
                ("O que é consentimento informado?", "Aceitação consciente após explicação clara de riscos."),
                ("Explique dilema moral.", "Escolha forçada entre valores conflitantes."),
            ],
        ),
        (
            "subjectMassPsychologyBasics",
            [
                ("O que é condicionamento clássico?", "Associação entre estímulo neutro e resposta reflexa."),
                ("Defina memória de trabalho.", "Memória de trabalho mantém informação por segundos."),
                ("O que é viés de confirmação?", "Tendência a buscar evidências que confirmem crenças."),
                ("O que mede um teste de QI?", "Aptidões cognitivas padronizadas em relação à população."),
            ],
        ),
        (
            "subjectMassEconomicsIntro",
            [
                ("O que é oferta e demanda?", "Preço equilibra quantidade ofertada e demandada."),
                ("Defina inflação.", "Inflação é aumento generalizado e persistente de preços."),
                ("O que é PIB?", "PIB soma bens e serviços finais produzidos em período."),
                ("O que é custo de oportunidade?", "Valor da melhor alternativa renunciada."),
            ],
        ),
        (
            "subjectMassLawBasics",
            [
                ("O que é contrato?", "Acordo de vontades que cria obrigações."),
                ("Defina presunção de inocência.", "Acusado é inocente até prova judicial contrária."),
                ("O que é habeas corpus?", "Remédio contra prisão ilegal ou abuso."),
                ("O que são direitos fundamentais?", "Garantias essenciais da dignidade humana."),
            ],
        ),
        (
            "subjectMassPublicHealth",
            [
                ("O que é vacina?", "Vacina estimula imunidade contra agente infeccioso."),
                ("Defina epidemia.", "Epidemia é aumento anormal de casos de doença em região."),
                ("O que é saneamento básico?", "Água tratada, esgoto e resíduos seguros."),
                ("Por que lavar as mãos?", "Reduz transmissão de microrganismos."),
            ],
        ),
        (
            "subjectMassPythonBasics",
            [
                ("O que é lista em Python?", "Lista é sequência mutável entre colchetes."),
                ("Para que serve def?", "def define uma função reutilizável."),
                ("O que é um dicionário Python?", "Mapeia chaves a valores com acesso rápido."),
                ("Como comentar uma linha?", "Use # antes do texto na mesma linha."),
            ],
        ),
        (
            "subjectMassWebFront",
            [
                ("O que é HTML?", "HTML estrutura conteúdo em páginas web."),
                ("Para que serve CSS?", "CSS define estilo e layout visual."),
                ("O que é DOM?", "DOM representa documento HTML como árvore de nós."),
                ("O que significa responsivo?", "Layout adapta-se a diferentes tamanhos de tela."),
            ],
        ),
        (
            "subjectMassSqlBasics",
            [
                ("O que faz SELECT?", "SELECT consulta linhas e colunas de tabelas."),
                ("Para que serve WHERE?", "WHERE filtra linhas por condição."),
                ("O que é chave primária?", "Identificador único de cada linha."),
                ("O que é JOIN?", "JOIN combina linhas de duas ou mais tabelas."),
            ],
        ),
        (
            "subjectMassNetworking",
            [
                ("O que é endereço IP?", "IP identifica host em rede."),
                ("Para que serve DNS?", "DNS traduz nomes de domínio em endereços IP."),
                ("O que é porta TCP?", "Porta identifica serviço dentro do host."),
                ("O que é latência de rede?", "Atraso entre envio e recepção de pacotes."),
            ],
        ),
        (
            "subjectMassCybersecurity",
            [
                ("O que é phishing?", "Fraude que engana para roubar credenciais."),
                ("Defina MFA.", "Autenticação multifator exige mais de um fator."),
                ("O que é ransomware?", "Malware que cifra dados e exige resgate."),
                ("Por que atualizar software?", "Correções fecham falhas de segurança."),
            ],
        ),
        (
            "subjectMassAutomotive",
            [
                ("O que é motor híbrido?", "Combina motor térmico e elétrico."),
                ("Para que serve câmbio?", "Câmbio adapta torque e rotação às marchas."),
                ("O que é ABS?", "ABS evita travamento das rodas na frenagem."),
                ("O que mede odômetro?", "Distância total percorrida pelo veículo."),
            ],
        ),
        (
            "subjectMassAviation",
            [
                ("O que gera sustentação em asa?", "Perfil da asa cria pressão diferencial e sustentação."),
                ("Para que serve trem de pouso?", "Suporta decolagem, pouso e taxiamento."),
                ("O que é cabine pressurizada?", "Mantém ar respirável em grande altitude."),
                ("O que é torre de controle?", "Coordena decolagens e pousos no aeródromo."),
            ],
        ),
        (
            "subjectMassRailTransport",
            [
                ("O que é bitola?", "Distância entre trilhos paralelos."),
                ("Para que serve pantógrafo?", "Coleta energia elétrica da catenária."),
                ("O que é sinalização ferroviária?", "Indica velocidade e ocupação de trechos."),
                ("O que é metrô?", "Ferrovia urbana de alta capacidade."),
            ],
        ),
        (
            "subjectMassNavalBasics",
            [
                ("O que é empuxo?", "Força vertical que equilibra peso do navio flutuando."),
                ("Para que serve leme?", "Leme controla guinada e direção."),
                ("O que é calado?", "Profundidade vertical submersa do casco."),
                ("O que é borda?", "Lateral do casco acima da linha d'água."),
            ],
        ),
        (
            "subjectMassArchitecture",
            [
                ("O que é planta baixa?", "Vista superior cortada mostrando ambientes."),
                ("Defina fachada.", "Face externa visível do edifício."),
                ("O que é carga estrutural?", "Peso que vigas e pilares devem suportar."),
                ("O que é ventilação cruzada?", "Entrada e saída de ar em lados opostos."),
            ],
        ),
        (
            "subjectMassVisualArts",
            [
                ("O que é perspectiva linear?", "Técnica que simula profundidade com horizonte e vanishing points."),
                ("Para que serve priming em tela?", "Prepara superfície para aderência da tinta."),
                ("O que é paleta de cores?", "Conjunto de cores escolhidas para obra."),
                ("O que é escultura em relevo?", "Forma projetada a partir de plano de fundo."),
            ],
        ),
        (
            "subjectMassPhotography",
            [
                ("O que é abertura do diafragma?", "Controla quantidade de luz e profundidade de campo."),
                ("Para que serve ISO?", "ISO amplifica sensibilidade do sensor à luz."),
                ("O que é obturador?", "Mecanismo que define tempo de exposição."),
                ("O que é composição regra dos terços?", "Divide quadro em grades para equilibrar elementos."),
            ],
        ),
        (
            "subjectMassFashionTextiles",
            [
                ("O que é algodão?", "Fibra natural macia de plantas do gênero Gossypium."),
                ("Defina poliéster.", "Fibra sintética derivada de petroquímica."),
                ("O que é trama e urdume?", "Urdume é longitudinal; trama cruza na teia."),
                ("O que é denim?", "Tecido resistente usado em calças jeans."),
            ],
        ),
        (
            "subjectMassGardening",
            [
                ("O que é adubação orgânica?", "Uso de composto ou esterco para nutrir solo."),
                ("Para que podar plantas?", "Podar orienta crescimento e remove partes doentes."),
                ("O que é drenagem em vaso?", "Evita encharcar raízes com saída de água."),
                ("O que é pH do solo?", "Indica acidez que afeta absorção de nutrientes."),
            ],
        ),
        (
            "subjectMassSleepScience",
            [
                ("O que é ritmo circadiano?", "Ciclo interno de aproximadamente 24 horas."),
                ("Para que serve sono REM?", "REM associa-se a consolidação de memória e sonhos vívidos."),
                ("O que é higiene do sono?", "Hábitos que favorecem adormecer e manter sono."),
                ("Por que evitar telas antes de dormir?", "Luz azul atrasa liberação de melatonina."),
            ],
        ),
        (
            "subjectMassStudySkills",
            [
                ("O que é técnica Pomodoro?", "Blocos de foco com pausas curtas programadas."),
                ("Para que serve mapa mental?", "Organiza ideias com ramificações visuais."),
                ("O que é repetição espaçada?", "Revisar conteúdo em intervalos crescentes."),
                ("Por que dormir após estudar?", "Sono ajuda consolidação de memória."),
            ],
        ),
        (
            "subjectMassEnvironment",
            [
                ("O que é pegada de carbono?", "Emissões de gases estufa atribuídas a atividade."),
                ("Defina reciclagem.", "Processar resíduos para novos materiais."),
                ("O que é biodiversidade?", "Variedade de vida em ecossistema ou planeta."),
                ("O que é desmatamento?", "Remoção de cobertura florestal."),
            ],
        ),
        (
            "subjectMassRenewableEnergy",
            [
                ("Como painéis solares geram eletricidade?", "Efeito fotoelétrico em células semicondutoras."),
                ("O que é turbina eólica?", "Converte energia cinética do vento em rotação."),
                ("O que é biomassa energética?", "Matéria orgânica usada como combustível."),
                ("O que é hidrelétrica?", "Usa queda d'água para girar turbinas."),
            ],
        ),
        (
            "subjectMassSpaceTech",
            [
                ("O que é estágio de foguete?", "Seção com propelentes e motor que pode ser largada."),
                ("Para que serve casulo térmico?", "Protege carga de calor na reentrada."),
                ("O que é órbita baixa?", "Órbita próxima da Terra para satélites."),
                ("O que é ISS?", "Estação Espacial Internacional em órbita terrestre."),
            ],
        ),
        (
            "subjectMassOceanography",
            [
                ("O que é maré?", "Oscilação do nível do mar por atração lunar e solar."),
                ("Defina corrente oceânica.", "Fluxo persistente de água marinha."),
                ("O que é zona pelágica?", "Coluna de água longe do fundo costeiro."),
                ("O que é acidificação dos oceanos?", "Queda do pH pelo aumento de CO2 dissolvido."),
            ],
        ),
        (
            "subjectMassMeteorology",
            [
                ("O que é frente fria?", "Limite onde ar frio desloca ar mais quente."),
                ("Para que serve barômetro?", "Mede pressão atmosférica."),
                ("O que é um ciclone?", "Sistema de baixa pressão com ventos giratórios."),
                ("O que é índice UV?", "Mede risco de radiação ultravioleta."),
            ],
        ),
        (
            "subjectMassTimeZones",
            [
                ("O que é UTC?", "Tempo Universal Coordenado referência global."),
                ("Por que horário de verão?", "Ajusta relógios para melhor uso da luz natural."),
                ("O que é fuso horário?", "Região que adota mesmo deslocamento em relação ao UTC."),
                ("Quantos fusos aproximadamente?", "Há cerca de vinte e quatro referências principais."),
            ],
        ),
        (
            "subjectMassCurrencies",
            [
                ("O que é taxa de câmbio?", "Preço de uma moeda em relação a outra."),
                ("Para que serve banco central?", "Regula moeda, juros e estabilidade."),
                ("O que é inflação monetária?", "Perda de poder de compra da moeda."),
                ("O que é criptomoeda?", "Ativo digital baseado em criptografia e ledger."),
            ],
        ),
        (
            "subjectMassLanguageLearning",
            [
                ("O que é fluência?", "Capacidade de usar língua com espontaneidade."),
                ("Para que serve flashcard?", "Repetição ativa de vocabulário."),
                ("O que é falso cognato?", "Palavras parecidas com sentidos diferentes."),
                ("O que é input compreensível?", "Exposição um pouco acima do nível atual."),
            ],
        ),
        (
            "subjectMassWorkplaceEtiquette",
            [
                ("Por que pontualidade importa?", "Demonstra respeito pelo tempo da equipe."),
                ("O que é feedback construtivo?", "Crítica objetiva com sugestão de melhoria."),
                ("Para que serve ata de reunião?", "Registra decisões e responsáveis."),
                ("O que é escuta ativa?", "Atenção plena e confirmação do entendimento."),
            ],
        ),
        (
            "subjectMassFirstAid",
            [
                ("O que fazer em queimadura leve?", "Resfrie com água limpa e proteja a pele."),
                ("Quando chamar emergência?", "Perda de consciência, respiração irregular ou dor intensa."),
                ("O que é manobra de Heimlich?", "Ajuda a desobstruir vias aéreas superiores."),
                ("Por que elevar membro ferido?", "Pode reduzir sangramento em certos casos."),
            ],
        ),
        (
            "subjectMassMentalWellness",
            [
                ("O que é grounding sensorial?", "Técnica que ancora atenção no corpo presente."),
                ("Para que serve respiração 4-7-8?", "Padrão que pode acalmar sistema nervoso."),
                ("O que é estigma em saúde mental?", "Preconceito que dificulta buscar ajuda."),
                ("Quando procurar terapeuta?", "Quando sofrimento interfere na vida diária."),
            ],
        ),
        (
            "subjectMassPersonalFinance",
            [
                ("O que é orçamento doméstico?", "Planejamento de receitas e despesas."),
                ("Defina juros compostos.", "Juros calculados sobre principal e juros acumulados."),
                ("O que é fundo de emergência?", "Reserva para imprevistos financeiros."),
                ("O que é diversificação de investimentos?", "Espalhar risco entre vários ativos."),
            ],
        ),
        (
            "subjectMassRealEstate",
            [
                ("O que é IPTU?", "Imposto sobre propriedade predial urbana."),
                ("Para que serve escritura?", "Documento que registra transferência de imóvel."),
                ("O que é condomínio?", "Regime de propriedade compartilhada de áreas."),
                ("O que é avaliação de imóvel?", "Estimativa de valor de mercado."),
            ],
        ),
        (
            "subjectMassTravelPacking",
            [
                ("Por que levar adaptador de tomada?", "Tomadas mudam formato entre países."),
                ("O que é bagagem de mão?", "Mala que viaja na cabine com limites de tamanho."),
                ("Para que seguro viagem?", "Cobre despesas médicas e imprevistos."),
                ("O que é roaming?", "Uso de celular fora da rede doméstica com taxas."),
            ],
        ),
        (
            "subjectMassBoardGames",
            [
                ("O que é worker placement?", "Mecânica de colocar peões em ações limitadas."),
                ("Defina deck building.", "Construir baralho durante a partida."),
                ("O que é eurogame?", "Estilo com pouca sorte e otimização de recursos."),
                ("O que é RPG de mesa?", "Narrativa colaborativa com regras e dados."),
            ],
        ),
        (
            "subjectMassChessBasics",
            [
                ("Como a torre se move?", "Em linhas retas horizontais ou verticais."),
                ("O que é roque?", "Movimento coordenado rei e torre sob condições."),
                ("O que é xeque?", "Rei ameaçado deve sair da ameaça."),
                ("O que é en passant?", "Captura especial de peão em certa condição."),
            ],
        ),
        (
            "subjectMassCoffeeCulture",
            [
                ("O que é espresso?", "Extração curta sob pressão com crema."),
                ("Para que serve moagem fina?", "Aumenta superfície de contato na extração."),
                ("O que é latte art?", "Desenho na espuma do leite vaporizado."),
                ("O que é torra clara?", "Preserva acidez e notas florais."),
            ],
        ),
        (
            "subjectMassWineBasics",
            [
                ("O que é tanino?", "Composto que dá adstringência ao vinho tinto."),
                ("Para que decantar?", "Oxigena e separa sedimentos."),
                ("O que é terroir?", "Conjunto de solo, clima e cultivo que molda o vinho."),
                ("O que é harmonização?", "Escolher comida que realça o vinho."),
            ],
        ),
        (
            "subjectMassMythology",
            [
                ("Quem era Zeus na mitologia grega?", "Zeus era rei dos deuses do Olimpo."),
                ("O que é panteão?", "Conjunto de divindades de uma cultura."),
                ("Quem foi Thor na mitologia nórdica?", "Deus do trovão com martelo Mjolnir."),
                ("O que é mito fundador?", "Narrativa que explica origem de povo ou cidade."),
            ],
        ),
        (
            "subjectMassLogicPuzzles",
            [
                ("O que é sudoku?", "Grade 9x9 com dígitos 1-9 sem repetir linha, coluna e bloco."),
                ("Defina quebra-cabeça lógico.", "Problema resolvido por dedução sem adivinhação."),
                ("O que é paradoxo?", "Argumento com conclusões aparentemente contraditórias."),
                ("O que é indução matemática?", "Prova para todos os naturais com passo base e indutivo."),
            ],
        ),
    ]
    for stem, pairs in topics:
        write_jsonl(stem, pairs)
    print(f"wrote {len(topics)} files under storage/datasets/pending/")


if __name__ == "__main__":
    main()
