"""Interactive local license verification. Never prints or writes a raw key.

Run with .cleanenv/Scripts/python.exe. Only TabPFN's official authentication
API handles acceptance verification/cache; this script never accepts terms.
"""
import argparse
import getpass
import os
import sys

def main():
    parser=argparse.ArgumentParser(description='Privately configure and verify local TabPFN access')
    parser.add_argument('--check-only',action='store_true',help='Verify an existing credential without prompting')
    args=parser.parse_args()
    secret=None
    if not args.check_only:
        if not sys.stdin.isatty():
            print('Open PowerShell or Windows Terminal and run this script there. Do not paste your key into chat.')
            return 2
        print('Accept the TabPFN-3.5 model license in your Prior Labs account first: https://ux.priorlabs.ai')
        print('Your API key will not be shown, printed, or saved by this script.')
        secret=getpass.getpass('Paste your Prior Labs API key here, then press Enter (typing is hidden): ').strip()
        if not secret:
            print('No key was entered. Run this command again and paste the complete API key at the private prompt.')
            return 2
        os.environ['TABPFN_TOKEN']=secret
    os.environ['TABPFN_NO_BROWSER']='1'
    print('Checking access with the official TabPFN library. Please wait...',flush=True)
    try:
        from tabpfn.browser_auth import ensure_license_accepted
        # This installed API expects the SHORT repository name; it adds the
        # Prior-Labs namespace itself.
        ensure_license_accepted('tabpfn_3_5')
        print('\nSUCCESS: License verified. TabPFN has cached your authentication locally.')
        print('You can close this terminal and tell the assistant: License verified.')
        return 0
    except Exception as exc:
        message=str(exc)
        if secret:message=message.replace(secret,'[REDACTED]')
        print('\nNOT VERIFIED: '+type(exc).__name__)
        print(message)
        print('\nIf the license is not accepted, open https://ux.priorlabs.ai and accept TabPFN-3.5 for the SAME account that created the key, then run this script again.')
        print('You may share the error message with the assistant, but never share your API key.')
        return 1
    finally:
        if secret:os.environ.pop('TABPFN_TOKEN',None)

if __name__=='__main__':sys.exit(main())
