# LLM Purchase Intent

[English](README.md) · **Português**

**Pesquisa de intenção de compra com painel sintético de LLM**, pelo método **SSR (Semantic Similarity Rating)**
da PyMC Labs com a Colgate-Palmolive, empacotada como skill do Claude Code e adaptada para o português do Brasil.

Você descreve o produto e as variantes que quer comparar (preço, plano, oferta); 100 personas sorteadas do seu
público respondem em texto livre a cada uma; o embedding de cada resposta vira uma nota de 1 a 5. Sai a ordem entre
as variantes, a diferença com intervalo de confiança, as objeções e o que faria a pessoa comprar.

> **Serve para ordenar conceitos e levantar objeções antes de gastar com pesquisa de verdade.
> Não é taxa de conversão.** Leia [Limites](#limites) antes de citar qualquer número.

---

## 1. A origem: o paper

> Benjamin F. Maier, Ulf Aslak, Luca Fiaschi, Nina Rismal, Kemble Fletcher, Christian C. Luhmann, Robbie Dow,
> Kli Pappas, Thomas V. Wiecki. **LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of
> Likert Ratings.** arXiv:2510.08338, 2025. [arxiv.org/abs/2510.08338](https://arxiv.org/abs/2510.08338)

- **Quem fez:** sete autores da [PyMC Labs](https://www.pymc-labs.com) (consultoria de estatística bayesiana, a
  equipe por trás da biblioteca PyMC) e dois da **Colgate-Palmolive** (Nova York): Robbie Dow e Kli Pappas.
  Os autores correspondentes são Benjamin F. Maier (PyMC Labs) e Kli Pappas (Colgate-Palmolive).
- **Quando:** v1 em 9/10/2025, revisado até a v3 em 27/10/2025. 28 páginas, 35 figuras, licença CC BY 4.0.
- **Implementação oficial:** [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating)
  (Python, Apache-2.0). **Este repo não usa nem copia aquele código:** é uma implementação própria do método
  descrito no paper, com âncoras, prompts e leituras diferentes (ver [seção 5](#5-o-que-muda-nesta-réplica)).
- **Repercussão:** o resultado circulou como "a IA prevê o que você vai comprar"
  ([VentureBeat](https://venturebeat.com/ai/this-new-ai-technique-creates-digital-twin-consumers-and-it-could-kill-the),
  [Decrypt](https://decrypt.co/343838/ai-models-might-be-able-to-predict-what-youll-buy-better-than-you-can),
  [Research Live](https://www.research-live.com/article/news/llms-could-simulate-human-survey-responses-finds-study/id/5143836)).
  O paper é mais modesto que as manchetes: mede **intenção declarada**, não compra.

### Por que uma empresa de bens de consumo quer isso

Empresas como a Colgate testam dezenas de **conceitos de produto** (uma imagem com nome, benefício e preço) em
painéis de consumidores antes de decidir o que lançar. O paper abre lembrando que pesquisa de consumidor custa às
empresas bilhões de dólares por ano. Cada rodada de painel leva semanas e custa caro, e a maior parte dos conceitos
testados morre ali.

Se um LLM pudesse fazer o papel do consumidor de forma confiável, a empresa poderia **triar dezenas de conceitos
num painel sintético** e mandar ao painel humano só os promissores. É a proposta explícita da PyMC Labs no
[post de lançamento](https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research): testar mais ideias, mais rápido,
e guardar o painel caro para os finalistas.

### O problema que eles resolveram

A tentativa óbvia é perguntar ao LLM: "numa escala de 1 a 5, qual a chance de você comprar?". O paper chama isso de
**DLR (Direct Likert Rating)** e mostra por que não funciona: o modelo responde quase sempre **3**, a opção "segura",
e quase nunca 1 ou 5, enquanto as pessoas reais respondem quase tudo 4 ou 5. A média ainda ordena os produtos
razoavelmente (cerca de 80% da correlação possível), mas a **distribuição** é falsa: similaridade KS de 0,26 no
GPT-4o e 0,39 no Gemini 2.0 Flash. Empurrar o modelo para os extremos pelo prompt melhora a distribuição e piora a
ordenação.

## 2. Como o SSR funciona

```
persona (idade, renda, região…) ──┐
conceito do produto ──────────────┼─► LLM responde em TEXTO LIVRE, sem número
                                  │   "Provavelmente não compraria, já uso uma marca que gosto…"
                                  ▼
                       embedding da resposta
                                  │  similaridade de cosseno com 5 frases-âncora
                                  │  ("com certeza não compraria" … "com certeza compraria")
                                  ▼
            p(nota) ∝ similaridade − similaridade mínima        → distribuição de 1 a 5
            média sobre 6 conjuntos de âncoras                    (não uma nota só)
```

1. **Persona:** cada consumidor sintético recebe um perfil demográfico (no paper: idade, gênero, renda, região,
   etnia).
2. **Texto livre:** o LLM lê o conceito e diz, em palavras, o quanto compraria e por quê.
3. **Mapeamento:** a resposta é comparada por embedding (OpenAI `text-embedding-3-small` no paper) a cinco frases
   de referência, uma por ponto da escala. Subtrair a similaridade mínima é o que faz a distribuição não sair
   achatada, porque todas as similaridades ficam parecidas. O resultado é a média sobre seis conjuntos de frases.
4. **Painel:** a distribuição da pesquisa é a média das distribuições individuais.

O paper compara três métodos: **DLR** (nota direta), **FLR** (o texto livre é classificado por um segundo LLM
"especialista em Likert") e **SSR** (o texto livre é classificado por embedding).

## 3. Como funcionou nos dados da Colgate

**Os dados.** 57 pesquisas reais de conceitos de **produtos de higiene pessoal**, com 150 a 400 participantes cada
nos EUA, **9.300 respostas humanas** no total, feitas numa plataforma digital de pesquisa. O paper diz apenas que as
pesquisas foram conduzidas por "uma corporação líder nesse mercado" e não a nomeia; dois autores são da
Colgate-Palmolive. A intenção média real era 4,0 em 5, bem otimista.

**As métricas.**
- **Correlation attainment (ρ):** a correlação entre as médias sintéticas e as reais, dividida pelo teto, que é a
  correlação entre duas metades aleatórias das próprias pessoas (o quanto o humano concorda consigo mesmo num
  reteste). 100% = tão bom quanto refazer a pesquisa com outras pessoas.
- **Similaridade KS:** 1 menos a distância de Kolmogorov-Smirnov entre as distribuições de notas. 1 = idênticas.

**Os resultados** (conceito com imagem, persona completa):

| Método | ρ GPT-4o | ρ Gemini 2.0 Flash | KS GPT-4o | KS Gemini |
|---|---|---|---|---|
| DLR: nota direta | ~80% | ~80% | 0,26 | 0,39 |
| FLR: texto livre + LLM classificador | 85% | 90% | 0,72 | 0,59 |
| **SSR: texto livre + embedding** | **90%** | ~90% | **0,88** | **0,80** |
| LightGBM treinado em metade das pesquisas | 65% | — | 0,80 | — |

O SSR chega a **90% da confiabilidade teste-reteste humana** com distribuição realista. O resumo do paper diz
"KS > 0,85", mas isso vale para o GPT-4o; o Gemini fica em 0,80. Um modelo de machine learning tradicional, treinado
com os dados reais, perde para o LLM sem treino nenhum.

**O que mais o paper achou:**
- **Persona é o que dá sinal.** Sem dados demográficos, a distribuição continua boa (KS 0,91, média 4,0), mas a
  ordenação despenca de ~92% para ~50%. Sem um perfil concreto, o LLM avalia tudo de forma positiva e parecida.
- **Demografia replicada em parte.** A intenção em forma de U invertido pela idade e o efeito da renda (quem
  declara aperto financeiro compra menos) apareceram nos consumidores sintéticos. Gênero e região, não.
- **Atributos do produto replicados:** categoria, origem do conceito e faixa de preço moveram a intenção sintética
  na mesma direção que a real.
- **Imagem ajuda.** Conceito só em texto piorou a correlação do GPT-4o de 90% para 82,5% (tabela do paper).
- **Bônus qualitativo:** as respostas em texto dizem *por que* a pessoa compraria ou não. Os autores observaram
  menos viés positivo do que nos painéis humanos.

**O que não se sabe.** O paper não relata uso em produção na Colgate, nem custo, nem tempo economizado: é um estudo
de validação retrospectivo, que compara o sintético com pesquisas que a empresa já tinha feito. As frases-âncora foram
afinadas à mão nessas mesmas 57 pesquisas, então a generalização para outras categorias não foi testada.

## 4. Por que replicar

O paper validou o método para uma multinacional com orçamento de pesquisa e décadas de dados de survey. Quem mais
precisa dele não tem nenhum dos dois: fundadores e times pequenos lançando produtos de consumo, que precisam decidir
preço, plano e paywall **antes** de existir cliente para perguntar, e para quem painel contratado não cabe no
orçamento.

O uso que os próprios autores propõem é exatamente esse: **triar conceitos** (preço, plano, o que o plano pago
entrega) num painel sintético barato, achar as objeções e levar para gente de verdade só as duas ou três hipóteses
que sobram. Esta skill empacota esse fluxo para rodar numa tarde, em português, no notebook, com as salvaguardas que
os resultados do paper pedem: persona concreta para cada respondente, comparação pareada com intervalo de confiança
e um relatório que diz o que os números não podem afirmar.

O piloto teve 600 respostas (100 personas × 6 conceitos de preço de um app de consumo). Duas lições dele estão
dentro da skill: mudar **uma variável por conceito**, senão não se sabe qual mudança moveu a intenção; e ler a
**1ª frase** separada (próxima seção).

## 5. O que muda nesta réplica

| | Paper | Esta skill |
|---|---|---|
| Idioma e mercado | inglês, EUA | português, Brasil |
| LLM | GPT-4o, Gemini 2.0 Flash | Claude Sonnet, pela CLI `claude -p` com settings neutras |
| Embedding | OpenAI `text-embedding-3-small` | `paraphrase-multilingual-mpnet-base-v2`, local, sem custo |
| Âncoras | 6 conjuntos × 5, afinados nos dados reais | 6 conjuntos × 5 em português, escritos para cada ação ("assinaria", "compraria") |
| Estímulo | imagem do conceito | só texto |
| Personas | demografia das pesquisas reais | sorteadas de atributos ponderados, com atributos condicionais (ocupação × idade) |
| Validação | contra 9.300 respostas humanas | **nenhuma ainda** (ver próximo passo) |
| Leituras | resposta inteira | resposta inteira **e só a 1ª frase**, mais comparação pareada com bootstrap |

**A leitura da 1ª frase é nossa.** As respostas do Claude são longas, com veredito e motivos, e a resposta inteira
puxa todas as notas para perto de 3: no piloto, seis variantes ficaram a 0,10 ponto umas das outras. A primeira
frase é o veredito ("Dificilmente eu assinaria.") e espalhou os mesmos conceitos por 0,83 ponto, batendo com a
leitura humana das respostas. Reportamos as duas.

## Limites

1. **Sem âncora humana.** O paper só pôde afirmar "90%" porque tinha 9.300 respostas reais para comparar. Aqui não
   há. Os números absolutos não são taxa de conversão e não vão para pitch.
2. **A escala comprime** com respostas longas, por isso a leitura da 1ª frase.
3. **Segmentos quase não se separam:** personas descritas por atributos se parecem. O próprio paper não conseguiu
   replicar gênero e região.
4. **O embedding local erra negação:** "nunca pagaria, o grátis me basta" ainda leva ~15% de peso na nota 5.
5. **Intenção declarada não é compra.** O paper diz o mesmo: o consumidor sintético não tem orçamento, contexto
   cultural nem exposição a marketing.
6. **O LLM tende a gostar do que está bem descrito.** O prompt pede honestidade e objeções reais; isso reduz o viés,
   não o elimina.

**O próximo passo que transforma isso em dado:** fazer a mesma pergunta aberta a 30–50 usuários reais e passar as
respostas pelo mesmo `ssr.py`. A diferença entre o painel real e o sintético mede o desvio e recalibra as âncoras.
É a validação que o paper fez e esta réplica ainda não fez.

## Instalação e uso

Como skill do Claude Code:

```bash
git clone https://github.com/aliborhothamud/llm-purchase-intent ~/.claude/skills/llm-purchase-intent
```

Depois é só pedir ao Claude algo como "testa a intenção de compra do plano pago por R$ 19,90 contra R$ 29,90". O
`SKILL.md` conduz o resto: montar o `estudo.json`, mostrar o custo, gerar, medir e escrever o relatório.

Sem o Claude Code conduzindo:

```bash
PY=$(scripts/setup.sh)                                   # venv em ~/.cache/pesquisa-ssr (uma vez)
cp references/estudo-exemplo.json meu-estudo/estudo.json # edite produto, público e conceitos
$PY scripts/ssr.py custo           meu-estudo/estudo.json
$PY scripts/ssr.py checar-ancoras  meu-estudo/estudo.json
$PY scripts/ssr.py gerar           meu-estudo/estudo.json   # 1 chamada `claude -p` por persona × conceito
$PY scripts/ssr.py ssr             meu-estudo/estudo.json   # resultado.json + resultado.md
$PY scripts/ssr.py condicoes       meu-estudo/estudo.json   # frases "só se / desde que"
```

Requisitos: Python 3.10+, a [CLI do Claude Code](https://claude.com/claude-code) autenticada (a geração usa a cota
dela) e ~1 GB para o modelo de embedding.

## Estrutura

```
SKILL.md                          instruções que o Claude segue
scripts/ssr.py                    personas, geração, SSR, pareado, condições
scripts/setup.sh                  cria o venv e baixa o modelo de embedding
references/estudo-exemplo.json    um estudo fictício (assinatura de café), como modelo
```

## Créditos e licença

- Método: Maier et al., 2025, [arXiv:2510.08338](https://arxiv.org/abs/2510.08338), PyMC Labs e Colgate-Palmolive
  (CC BY 4.0). Todo o crédito da ideia e da validação é deles.
- Implementação oficial do método: [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating) (Apache-2.0).
- Este repo: implementação independente, licença [MIT](LICENSE). Sem afiliação com a PyMC Labs nem com a
  Colgate-Palmolive.

**Fontes desta página:** [paper no arXiv](https://arxiv.org/abs/2510.08338) (v3, HTML) ·
[post da PyMC Labs](https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research) ·
[repositório oficial](https://github.com/pymc-labs/semantic-similarity-rating) · cobertura citada na seção 1.
Lidos em 02/12/2026.
