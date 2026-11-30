"""Build a blind validation set for the body states (version 2, 20 November 2026).

From the two pose matches, outfield defenders whose team is out of possession:

* **movement** (ball within 15 m): N episodes of at least 0.4 s for each of
  ``corre``, ``lato``, ``indietro`` (:mod:`bodystates.states`);
* **gaze** (ball within 30 m): N cases for each of four kinds, shown as the same
  five instants (0.5 s before, start, middle, end, 0.5 s after):
  ``palla`` (head on the ball the whole time), ``occhiata`` (a look around,
  :func:`bodystates.states.scans`), ``controllo`` (a check of the ball,
  :func:`bodystates.states.ball_checks`), ``altrove`` (head away the whole time).

Outputs in ``validation/`` (version 1 is kept in ``validation/v1/``):
``img/<id>.png`` (no hint of the tool's answer), ``samples.csv`` (the sheet),
``key.csv`` (the tool's answers — not to be opened before labelling) and
``labelling_page.html``, a self-contained page to label all cases with buttons and
copy the answers.

Usage: .venv/bin/python scripts/make_validation_set.py [N per kind, default 15]
"""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import extract, match, paths, states, viz  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
OUT = ROOT / "validation"
SEED = 2027
CTX = 12            # 0.5 s of context around gaze cases
STEADY = 25         # 1 s window for the steady gaze cases

QUESTIONS = {
    "movimento": ("Come si muove? Confronta la freccia ARANCIONE (petto) con la BLU (corsa): stessa direzione = "
                  "corre, ad angolo retto = lato, opposte = indietro.", ["corre", "lato", "indietro", "?"]),
    "sguardo": ("Dove guarda la testa (freccia VIOLA) rispetto alla palla (linea tratteggiata), nei 5 istanti? "
                "palla = sempre sulla palla · occhiata = sulla palla, per un attimo altrove, poi torna · "
                "controllo = altrove, per un attimo sulla palla, poi di nuovo altrove · altrove = sempre lontano dalla palla.",
                ["palla", "occhiata", "controllo", "altrove", "?"]),
}


def opponent(match_id: int, team_id: int) -> int:
    return next(t for t in match.teams(match_id) if t != team_id)


def defenders(s: pd.DataFrame) -> pd.Series:
    return (s.phase == "out of possession") & ~s.is_gk


def steady_windows(s: pd.DataFrame, cond, min_ball_m: float = 0.0) -> pd.DataFrame:
    """1-second windows where `cond(|head-ball|)` holds throughout, with 0.5 s of the same before and after."""
    s = s[np.isfinite(s.head_vs_ball)].sort_values(["match_id", "player_id", "frame"])
    a = np.abs(s.head_vs_ball.to_numpy())
    f, pid = s.frame.to_numpy(), s.player_id.to_numpy()
    ok = cond(a) & defenders(s).to_numpy() & (s.ball_m.to_numpy() >= min_ball_m) & (s.ball_m.to_numpy() < 30)
    new = np.r_[True, (pid[1:] != pid[:-1]) | (f[1:] != f[:-1] + 1) | (ok[1:] != ok[:-1])]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(a)] - 1
    rows = []
    need = STEADY + 2 * CTX
    for st, en in zip(starts, ends):
        if ok[st] and en - st + 1 >= need:
            mid = st + (en - st + 1) // 2
            w0 = mid - STEADY // 2
            r = s.iloc[w0]
            rows.append({"match_id": int(r.match_id), "player_id": int(r.player_id), "team_id": int(r.team_id),
                         "period": r.period, "name": r["name"], "role": r.role, "start": int(f[w0]),
                         "end": int(f[w0 + STEADY - 1])})
    return pd.DataFrame(rows)


def pick(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    return df.loc[rng.choice(df.index, min(n, len(df)), replace=False)]


def sample(rng) -> pd.DataFrame:
    parts = []
    S = pd.concat([states.body_states(m) for m in paths.POSE_MATCHES], ignore_index=True)
    d = S[defenders(S)]
    ep = states.episodes(d, "move", 10)
    ep = ep[ep.ball_m < 15]
    # the labelling page (in Italian) uses the Italian names that the states had in November 2026
    for st, it in (("forward", "corre"), ("sideways", "lato"), ("backward", "indietro")):
        parts.append(pick(ep[ep.state == st], N, rng).assign(tipo="movimento", state=it))
    near = lambda e: e[(e.phase == "out of possession") & (e.role != "GK") & (e.ball_m < 30)]  # noqa: E731
    parts.append(pick(near(states.scans(S)), N, rng).assign(tipo="sguardo", state="occhiata"))
    parts.append(pick(near(states.ball_checks(S)), N, rng).assign(tipo="sguardo", state="controllo"))
    parts.append(pick(steady_windows(S, lambda a: a <= states.ON_BALL_DEG), N, rng).assign(tipo="sguardo", state="palla"))
    parts.append(pick(steady_windows(S, lambda a: a > states.AWAY_DEG, states.SCAN_MIN_BALL_M), N, rng)
                 .assign(tipo="sguardo", state="altrove"))
    out = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out["id"] = [f"v{i + 1:03d}" for i in range(len(out))]
    out["mid"] = ((out.start + out.end) // 2).astype(int)
    return out


def moments(r) -> list[tuple[int, str]]:
    if r.tipo == "sguardo":
        frames = [r.start - CTX, r.start, r.mid, r.end, r.end + CTX]
        return list(zip(map(int, frames), ["0,5 s prima", "inizio", "metà", "fine", "0,5 s dopo"]))
    frames = np.linspace(r.start, r.end, 5).round().astype(int).tolist()
    return [(int(f), f"{(f - frames[0]) / 25:.2f} s") for f in frames]


def draw(sample_df: pd.DataFrame) -> None:
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    for m in paths.POSE_MATCHES:
        sub = sample_df[sample_df.match_id == m]
        records = extract.read_frames(paths.pose_archive(m), sorted({f for r in sub.itertuples() for f, _ in moments(r)}))
        st = states.body_states(m)
        for r in sub.itertuples():
            team_att = opponent(m, int(r.team_id))
            mom = moments(r)
            fig = plt.figure(figsize=(13, 3.6), layout="constrained")
            gs = fig.add_gridspec(1, 6, width_ratios=(1.5, 1, 1, 1, 1, 1))
            viz.body_panel(fig.add_subplot(gs[0, 0]), m, int(r.player_id), mom[0][0], mom[-1][0],
                           attacking_team=team_att, period=int(r.period), arrows=False, title="percorso (cerchio = fine)")
            axs = [fig.add_subplot(gs[0, k]) for k in range(1, 6)]
            viz.filmstrip(axs, records, st, m, int(r.player_id), mom, attacking_team=team_att, period=int(r.period),
                          show=("head",) if r.tipo == "sguardo" else ("chest", "run"))
            fig.suptitle(r.id, x=0.01, ha="left", fontsize=12)
            fig.savefig(OUT / "img" / f"{r.id}.png", dpi=110)
            plt.close(fig)


def page(sheet: pd.DataFrame) -> None:
    cards = []
    for i, r in sheet.iterrows():
        q, opts = QUESTIONS[r.tipo]
        b64 = base64.b64encode((OUT / "img" / f"{r.id}.png").read_bytes()).decode()
        radios = " ".join(f'<label><input type="radio" name="{r.id}" value="{o}" onchange="upd()"> {o}</label>' for o in opts)
        cards.append(f'<section><h2>{i + 1} di {len(sheet)} · {r.id}</h2><p>{html.escape(q)}</p>'
                     f'<img src="data:image/png;base64,{b64}" alt="{r.id}"><div class="opts">{radios}</div></section>')
    ids = ",".join(f'"{x}"' for x in sheet.id)
    (OUT / "labelling_page.html").write_text(f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Validazione degli stati del corpo</title>
<style>
:root {{ --bg:#fafaf7; --fg:#1b1b19; --muted:#5f5e5a; --line:#d8d6cc; --accent:#eb6834; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --fg:#ecebe6; --muted:#a8a69e; --line:#3a3b40; }} img {{ background:#fff; }} }}
body {{ background:var(--bg); color:var(--fg); font-family:-apple-system,Helvetica,Arial,sans-serif; max-width:1200px; margin:0 auto; padding:16px; line-height:1.5; }}
section {{ border-bottom:1px solid var(--line); padding:18px 0; }}
h2 {{ font-size:18px; margin:0 0 6px; }} p {{ color:var(--muted); margin:0 0 8px; }}
img {{ width:100%; height:auto; border-radius:8px; }}
.opts {{ display:flex; gap:18px; font-size:18px; margin-top:8px; flex-wrap:wrap; }} .opts label {{ cursor:pointer; }}
#out {{ width:100%; height:240px; font:14px ui-monospace,Menlo,monospace; }}
button {{ font-size:16px; padding:8px 16px; border-radius:8px; border:1px solid var(--accent); background:var(--accent); color:white; cursor:pointer; }}
#bar {{ position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); font-size:15px; z-index:2; }}
</style></head><body>
<div id="bar">Risposte date: <b id="n">0</b> di {len(sheet)}</div>
<h1 style="font-size:22px">Validazione alla cieca degli stati del corpo</h1>
<p>Per ogni immagine scegli una risposta; se non riesci a decidere scegli <b>?</b>. Le immagini non dicono cosa ha deciso lo strumento.
Alla fine premi <b>Copia le risposte</b> e incollale nella chat.</p>
{''.join(cards)}
<section><h2>Le tue risposte</h2><textarea id="out" readonly></textarea>
<p><button onclick="copia()">Copia le risposte</button> <span id="ok"></span></p></section>
<script>
const ids=[{ids}];
function upd(){{ let lines=[], n=0; for(const id of ids){{ const s=document.querySelector('input[name="'+id+'"]:checked');
 if(s){{n++; lines.push(id+' '+s.value);}} else lines.push(id+' (manca)'); }}
 document.getElementById('out').value=lines.join('\\n'); document.getElementById('n').textContent=n; }}
function copia(){{ const t=document.getElementById('out'); t.select(); try{{ navigator.clipboard.writeText(t.value); }}catch(e){{ document.execCommand('copy'); }}
 document.getElementById('ok').textContent='copiate'; }}
upd();
</script></body></html>""")


def main() -> None:
    rng = np.random.default_rng(SEED)
    s = sample(rng)
    draw(s)
    sheet = s[["id", "tipo"]].assign(etichetta="", nota="", etichettato_da="")
    sheet.to_csv(OUT / "samples.csv", index=False)
    s[["id", "tipo", "state", "match_id", "player_id", "name", "role", "start", "end", "mid"]].to_csv(OUT / "key.csv", index=False)
    page(sheet)
    print(f"{len(s)} campioni in {OUT}: {s.groupby(['tipo', 'state']).size().to_dict()}")


if __name__ == "__main__":
    main()
