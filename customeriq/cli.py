import argparse

def main():
    parser=argparse.ArgumentParser(description="CustomerIQ reproducible CPU research")
    parser.add_argument("command",choices=["audit","develop","segment","freeze","evaluate","report","verify","serve"])
    args=parser.parse_args()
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
        from .segmentation import run
        run()
    elif args.command=="evaluate":
        from .evaluation import evaluate
        evaluate()
    elif args.command=="report":
        from .report import report
        report()
    elif args.command=="verify":
        from .verify import verify
        verify()
    else:
        import uvicorn
        uvicorn.run("customeriq.api:app",host="127.0.0.1",port=8000)

if __name__=="__main__":main()
