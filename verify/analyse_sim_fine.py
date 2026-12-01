"""Check B tables: fine-grid simulator cells (verify/out_sim/) against the coarse-grid runs (sim/out/).
python verify/analyse_sim_fine.py > verify/sim_fine_tables.txt"""
import json, os
L10, L50 = 10 / (14 * 0.45), 50 / (14 * 0.45)
for cell in ("measured_high", "measured_low", "unshared0.75"):
    fn = f"verify/out_sim/arms_{cell}_fine_mult_summary.json"
    if not os.path.exists(fn):
        print(f"\n{cell}: not finished"); continue
    new = json.load(open(fn)); old = json.load(open(f"sim/out/arms_{cell}_ext_mult_summary.json"))
    print(f"\n=== {cell} (multiplicative, downward); new grid {new['ratios']}")
    print("held-out ARL0 new", {k: round(v, 1) for k, v in new["heldout_arl0"].items()})
    print("held-out ARL0 old", {k: round(v, 1) for k, v in old["heldout_arl0"].items()})
    for d in new["reported"]:
        k = f"{d}|-1"; n = new["summary"][k]; o = old["summary"].get(k)
        P = " ".join(f"{r:g}:{p:.2f}" for r, p in zip(new["ratios"], n["P"]))
        inside = ""
        if o:
            inside = f"; old {o['rho_star']:.1f} ({o['ci'][0]:.1f}-{o['ci'][1]:.1f}); new value inside old interval: {o['ci'][0] <= n['rho_star'] <= o['ci'][1]}"
        print(f"{d:12s} rho* {n['rho_star']:.1f} ({n['ci'][0]:.1f}-{n['ci'][1]:.1f}), margin {n['rho_star']/L10:.1f} vs 10 %, {n['rho_star']/L50:.2f} vs 50 %{inside}\n    P {P}")
    print("old not reported:", [d for d in old["reported"] if d not in new["reported"]], "new not reported:", [d for d in new["reported"] if d not in old["reported"]])
