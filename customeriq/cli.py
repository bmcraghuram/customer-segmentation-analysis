import argparse

def main():
    parser=argparse.ArgumentParser(description="CustomerIQ reproducible CPU research")
    parser.add_argument("command",choices=["audit","develop","segment","freeze","evaluate","report","verify","serve"])
    args=parser.parse_args()
    from .config import ROOT
    phase3=(ROOT/'runs/v3/prior_evidence_snapshot.json').exists()
    if phase3 and args.command in ['audit','develop','segment','freeze','evaluate']:
        raise RuntimeError('V1/V2 evidence is archived; use customeriq.phase3 modules for new experiments')
    if args.command=="audit":
        from .data import audit_and_split
        audit_and_split()
    elif args.command=="develop":
        from .research import develop
        develop()
    elif args.command=="freeze":
        from .research import freeze
        freeze()
    elif args.command=="segment":
        from .config import ROOT
        if (ROOT/'runs/v2/v1_preservation.json').exists():raise RuntimeError('v1 segmentation is archived; use follow-up studies for new work')
        from .segmentation import run
        run()
    elif args.command=="evaluate":
        from .evaluation import evaluate
        evaluate()
    elif args.command=="report":
        from .config import ROOT
        if phase3:
            from .phase3.report import report
        elif (ROOT/'runs/v2/v1_preservation.json').exists():
            from .followup.report import report
        else:from .report import report
        report()
    elif args.command=="verify":
        from .config import ROOT
        if phase3:
            from .phase3.validate import validate
        elif (ROOT/'runs/v2/v1_preservation.json').exists():
            from .followup.validate import validate
            validate()
        else:
            from .verify import verify
            verify()
    else:
        import uvicorn
        uvicorn.run("customeriq.api:app",host="127.0.0.1",port=8000,access_log=False)

if __name__=="__main__":main()
