"""
Intencao de compra sintetica pelo metodo SSR (Maier et al., PyMC Labs + Colgate-Palmolive, 2025,
"LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings").

Tudo vem de um estudo.json (ver references/estudo-exemplo.json). Etapas:
  personas        painel sintetico sorteado dos atributos ponderados (semente fixa)
  custo           quantas chamadas faltam (personas x conceitos ainda sem resposta)
  gerar           cada persona le UM conceito por chamada e responde em texto livre, sem numero
  ssr             embedding da resposta vs. conjuntos de frases-ancora -> distribuicao Likert 1-5;
                  duas leituras (resposta inteira e so a 1a frase), pareado vs. o conceito-base, aberturas
  checar-ancoras  sanidade: cada ancora deve cair na propria nota
  condicoes       extrai as frases condicionais ("so se", "se", "caso", "desde que") para codificar por tema

Uso:  python ssr.py <etapa> caminho/estudo.json
Respostas ja gravadas nao sao refeitas: adicionar conceito novo ao estudo e rodar `gerar` so chama o que falta.
"""
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELO_EMB = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

ANCORAS_PADRAO = [
    ["Com certeza não {acao}.", "Provavelmente não {acao}.", "Talvez sim, talvez não.",
     "Provavelmente {acao}.", "Com certeza {acao}."],
    ["Isso não é para mim, não tenho nenhum interesse.", "Acho difícil, tenho pouco interesse.",
     "Estou em dúvida, depende.", "Tenho bastante interesse, é bem provável.", "Quero muito, faria isso agora mesmo."],
    ["Zero chance.", "Pouca chance.", "Uma chance razoável, meio a meio.", "Uma boa chance.",
     "Chance muito alta, quase certeza."],
    ["Eu não faria isso de jeito nenhum.", "Eu dificilmente faria isso.", "Eu poderia fazer isso ou não, não sei.",
     "Eu provavelmente faria isso.", "Eu definitivamente faria isso."],
    ["Não me convenceu em nada.", "Me convenceu pouco.", "Me convenceu mais ou menos.",
     "Me convenceu bastante.", "Me convenceu totalmente."],
    ["Não vale a pena para mim.", "Acho que não valeria a pena.", "Não sei se valeria a pena.",
     "Acho que valeria a pena.", "Vale muito a pena, com certeza."],
]
NEG = r"^(dificilmente|provavelmente não|não |nao |acho que não|muito difícil|difícil|zero|nem |nunca|jamais|de jeito nenhum)"
POS = r"^(provavelmente (eu )?(sim|\w+ria)|com certeza|sim|eu \w+ria|\w+ria (sim|na hora|agora)|é bem provável|bem provável|muito provável|tenho uma boa chance|quero)"
CONDICIONAL = r"(só se|so se|somente se|desde que|caso |a não ser que|se )"


# ---------------------------------------------------------------- estudo
def carregar(caminho):
    e = json.loads(Path(caminho).read_text())
    base = Path(caminho).resolve().parent
    e["_saida"] = (base / e.get("saida", ".")).resolve()
    e["_saida"].mkdir(parents=True, exist_ok=True)
    e.setdefault("semente", 20261201)
    e.setdefault("n", 100)
    e.setdefault("modelo_llm", "sonnet")
    e.setdefault("paralelo", 8)
    e.setdefault("ancoras", ANCORAS_PADRAO)
    e.setdefault("base", next(iter(e["conceitos"])))
    for c in e["conceitos"].values():
        c["texto"] = c["texto"].replace("{produto}", e["descricao_produto"])
    return e


# ---------------------------------------------------------------- personas
def _sorteia(rng, opcoes):
    valores, pesos = zip(*opcoes)
    return rng.choices(valores, weights=pesos, k=1)[0]


def gerar_personas(e):
    rng = random.Random(e["semente"])
    personas = []
    for i in range(e["n"]):
        p = {"id": i + 1}
        for campo, opcoes in e["atributos"].items():
            if isinstance(opcoes, dict):  # atributo condicional: {"depende_de": "idade", "opcoes": {"18-24": [...]}}
                opcoes = opcoes["opcoes"][p[opcoes["depende_de"]]]
            v = _sorteia(rng, opcoes)
            p[campo] = v
            m = re.fullmatch(r"(\d+)-(\d+)", str(v))
            if campo.startswith("idade") and m:  # faixa "18-24" vira idade exata, a faixa fica para segmentar
                p["idade_exata"] = rng.randint(int(m[1]), int(m[2]))
        personas.append(p)
    (e["_saida"] / "personas.json").write_text(json.dumps(personas, ensure_ascii=False, indent=1))
    return personas


def prompt_sistema(e, p):
    linhas = "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in p.items() if k != "id")
    return (
        "Você é uma pessoa real com este perfil:\n" + linhas + "\n\n"
        "Você está respondendo uma pesquisa de consumo. Responda como essa pessoa responderia de verdade, "
        "com honestidade, incluindo dúvidas e objeções reais. Não seja educado demais: se não faria, diga."
    )


def prompt_usuario(c):
    return (
        f"Conceito de produto:\n\n{c['texto']}\n\nPergunta: {c['pergunta']}\n\n"
        "Responda em 1 a 3 frases, em primeira pessoa, em português do Brasil, dizendo o quanto você faria isso "
        "e por quê. NÃO use números nem escalas (nada de 'nota 4' ou '70%'). Responda só o texto da resposta."
    )


def chamar_llm(e, sistema, usuario):
    # Settings neutras: sem output style, hooks, CLAUDE.md nem ferramentas (senao o estilo do usuario contamina)
    cmd = ["claude", "-p", "--model", e["modelo_llm"], "--system-prompt", sistema,
           "--settings", '{"outputStyle":"default","hooks":{}}', "--no-session-persistence",
           "--tools", "", "--setting-sources", ""]
    env = {**os.environ, "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}
    r = None
    for _ in range(3):
        r = subprocess.run(cmd, input=usuario, capture_output=True, text=True, env=env, cwd="/tmp", timeout=180)
        texto = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("Warning:")).strip()
        if r.returncode == 0 and texto:
            return texto
    raise RuntimeError(f"claude falhou: {r.stderr[:300]}")


def _pendentes(e):
    arq = e["_saida"] / "personas.json"
    personas = json.loads(arq.read_text()) if arq.exists() else gerar_personas(e)
    if len(personas) != e["n"]:
        personas = gerar_personas(e)
    feitos = set()
    resp = e["_saida"] / "respostas.jsonl"
    if resp.exists():
        feitos = {(d["persona"], d["conceito"]) for d in map(json.loads, resp.read_text().splitlines())}
    return [(p, cid) for p in personas for cid in e["conceitos"] if (p["id"], cid) not in feitos], len(feitos)


def custo(e):
    tarefas, feitos = _pendentes(e)
    print(f"{len(tarefas)} chamadas a fazer ({feitos} já feitas), modelo {e['modelo_llm']}, "
          f"{e['paralelo']} em paralelo: ~{max(1, len(tarefas) * 12 // e['paralelo'] // 60)} min")


def gerar(e):
    tarefas, feitos = _pendentes(e)
    print(f"{len(tarefas)} chamadas a fazer ({feitos} já feitas)")

    def um(t):
        p, cid = t
        return {"persona": p["id"], "conceito": cid,
                "resposta": chamar_llm(e, prompt_sistema(e, p), prompt_usuario(e["conceitos"][cid]))}

    with ThreadPoolExecutor(e["paralelo"]) as ex, (e["_saida"] / "respostas.jsonl").open("a") as f:
        for i, d in enumerate(ex.map(um, tarefas), 1):
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(tarefas)}")


# ---------------------------------------------------------------- SSR
def _modelo():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELO_EMB)


def _ancoras(e, modelo, acao):
    import numpy as np
    return [np.asarray(modelo.encode([a.format(acao=acao) for a in conj], normalize_embeddings=True))
            for conj in e["ancoras"]]


def pmf_ssr(emb, ancoras):
    """Por conjunto: p ~ sim - min(sim) (formula do artigo, eps=0); depois media entre os conjuntos."""
    import numpy as np
    pmfs = []
    for A in ancoras:
        s = A @ emb
        s = s - s.min()
        pmfs.append(s / s.sum())
    return np.mean(pmfs, axis=0)


def primeira_frase(t):
    return re.split(r"(?<=[.!?])\s", t.strip())[0]


def veredito(t):
    a = primeira_frase(t).lower()
    return "não" if re.search(NEG, a) else "sim" if re.search(POS, a) else "talvez"


def checar_ancoras(e):
    import numpy as np
    m = _modelo()
    for cid, c in e["conceitos"].items():
        anc = _ancoras(e, m, c["acao"])
        acertos = total = 0
        for conj in e["ancoras"]:
            for nota, frase in enumerate(conj, 1):
                pmf = pmf_ssr(m.encode(frase.format(acao=c["acao"]), normalize_embeddings=True), anc)
                acertos += int(np.argmax(pmf) + 1 == nota)
                total += 1
        print(f"{cid}: âncora cai na própria nota em {acertos}/{total}")
    acao = next(iter(e["conceitos"].values()))["acao"]
    anc = _ancoras(e, m, acao)
    for t in [f"Eu nunca faria isso, não me serve.", f"Acho que {acao} sim, parece justo.",
              "Sei lá, talvez, teria que ver.", f"{acao.capitalize()} hoje mesmo, adorei.", "Duvido muito."]:
        pmf = pmf_ssr(m.encode(t, normalize_embeddings=True), anc)
        print(f"  {t!r} -> média {np.dot(pmf, range(1, 6)):.2f}  pmf {np.round(pmf, 2)}")


def ssr(e):
    import numpy as np
    S = e["_saida"]
    resp = [json.loads(l) for l in (S / "respostas.jsonl").read_text().splitlines()]
    resp = [r for r in resp if r["conceito"] in e["conceitos"]]
    m = _modelo()
    anc = {cid: _ancoras(e, m, c["acao"]) for cid, c in e["conceitos"].items()}
    E_int = m.encode([r["resposta"] for r in resp], normalize_embeddings=True, batch_size=32)
    E_1a = m.encode([primeira_frase(r["resposta"]) for r in resp], normalize_embeddings=True, batch_size=32)
    for r, ei, e1 in zip(resp, E_int, E_1a):
        for chave, emb in (("int", ei), ("1a", e1)):
            pmf = pmf_ssr(emb, anc[r["conceito"]])
            r[f"pmf_{chave}"] = [round(float(x), 4) for x in pmf]
            r[f"nota_{chave}"] = round(float(np.dot(pmf, range(1, 6))), 3)
        r["veredito"] = veredito(r["resposta"])
        r["tem_digito"] = bool(re.search(r"\d", r["resposta"]))
    (S / "respostas_ssr.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in resp) + "\n")

    def resumo(rs, chave):
        dist = np.array([r[f"pmf_{chave}"] for r in rs]).mean(axis=0)  # distribuicao do painel = media das pmfs
        return {"media": round(float(np.dot(dist, range(1, 6))), 2), "top2": round(float(dist[3:].sum()) * 100, 1),
                "dist": [round(float(x) * 100, 1) for x in dist]}

    nota = {(r["persona"], r["conceito"]): r["nota_1a"] for r in resp}
    ids = sorted({r["persona"] for r in resp})
    out = {"base": e["base"], "conceitos": {}}
    for cid, c in e["conceitos"].items():
        rs = [r for r in resp if r["conceito"] == cid]
        if not rs:
            continue
        s = {"rotulo": c["rotulo"], "n": len(rs), "inteira": resumo(rs, "int"), "primeira_frase": resumo(rs, "1a"),
             "vereditos": dict(Counter(r["veredito"] for r in rs)),
             "aberturas": Counter(" ".join(primeira_frase(r["resposta"]).lower().split()[:3]) for r in rs).most_common(3),
             "com_digito": sum(r["tem_digito"] for r in rs)}
        if cid != e["base"]:
            d = np.array([nota[(i, cid)] - nota[(i, e["base"])] for i in ids if (i, cid) in nota and (i, e["base"]) in nota])
            if len(d):
                bs = [np.mean(np.random.default_rng(b).choice(d, len(d))) for b in range(2000)]
                s["pareado"] = {"n": len(d), "diff": round(float(d.mean()), 2),
                                "ic95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                                "melhora": int((d > 0.15).sum()), "piora": int((d < -0.15).sum())}
        ordem = sorted(rs, key=lambda r: r["nota_1a"])
        s["mais_negativas"] = [r["resposta"] for r in ordem[:3]]
        s["mais_positivas"] = [r["resposta"] for r in ordem[-3:]]
        out["conceitos"][cid] = s
    (S / "resultado.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    linhas = ["| Conceito | 1ª frase (média · top-2) | Resposta inteira | Pareado vs base [IC95] | Melhora / piora | Vereditos não/talvez/sim |",
              "|---|---|---|---|---|---|"]
    for cid, s in out["conceitos"].items():
        p = s.get("pareado")
        par = f"{p['diff']:+.2f} [{p['ic95'][0]:+.2f}; {p['ic95'][1]:+.2f}]" if p else "base"
        mp = f"{p['melhora']} / {p['piora']}" if p else "—"
        v = s["vereditos"]
        linhas.append(f"| {s['rotulo']} | {s['primeira_frase']['media']:.2f} · {s['primeira_frase']['top2']:.0f}% | "
                      f"{s['inteira']['media']:.2f} · {s['inteira']['top2']:.0f}% | {par} | {mp} | "
                      f"{v.get('não', 0)}/{v.get('talvez', 0)}/{v.get('sim', 0)} |")
    tabela = "\n".join(linhas)
    (S / "resultado.md").write_text(tabela + "\n")
    print(tabela)
    dig = sum(s["com_digito"] for s in out["conceitos"].values())
    if dig:
        print(f"\n{dig} respostas têm dígito: confira se é preço copiado do conceito ou nota (proibida).")


def condicoes(e):
    resp = [json.loads(l) for l in (e["_saida"] / "respostas.jsonl").read_text().splitlines()]
    frases = []
    for r in resp:
        for f in re.split(r"(?<=[.!?])\s", r["resposta"]):
            if re.search(CONDICIONAL, f.lower()):
                frases.append({"conceito": r["conceito"], "persona": r["persona"], "frase": f.strip()})
    (e["_saida"] / "condicoes.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in frases) + "\n")
    print(f"{len(frases)} frases condicionais em {len(resp)} respostas -> condicoes.jsonl (codifique por tema lendo)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    etapa, est = sys.argv[1], carregar(sys.argv[2])
    {"personas": gerar_personas, "custo": custo, "gerar": gerar, "ssr": ssr,
     "checar-ancoras": checar_ancoras, "condicoes": condicoes}[etapa](est)
