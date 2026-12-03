"""Explicit secure mode, hashed bearer principals, RBAC and bounded limiters.

The in-process token buckets and hash-chain audit are single-worker controls;
distributed enforcement and externally anchored audit storage remain required.
"""
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass

@dataclass(frozen=True)
class Principal:
    identity:str
    role:str

class TokenBuckets:
    def __init__(self,capacity=120,period=60,max_entries=10000):
        self.capacity,self.period,self.max_entries=capacity,period,max_entries;self.items={};self.lock=threading.Lock()
    def allow(self,key):
        now=time.monotonic()
        with self.lock:
            if key not in self.items and len(self.items)>=self.max_entries:
                # Expired entries may be evicted; fail closed when still saturated.
                self.items={k:v for k,v in self.items.items() if now-v[1]<self.period*2}
                if len(self.items)>=self.max_entries:return False
            tokens,last=self.items.get(key,(self.capacity,now));tokens=min(self.capacity,tokens+(now-last)*self.capacity/self.period)
            accepted=tokens>=1;self.items[key]=(tokens-1 if accepted else tokens,now)
            return accepted

class Security:
    def __init__(self):
        self.production=os.getenv('CUSTOMERIQ_MODE','development')=='production';self.principals=[]
        if os.getenv('CUSTOMERIQ_MODE','development') not in ['development','production']:raise ValueError('Unknown security mode')
        self.allowed_hosts=set(os.getenv('CUSTOMERIQ_ALLOWED_HOSTS','127.0.0.1,localhost,testserver').split(','))
        self.require_https=os.getenv('CUSTOMERIQ_REQUIRE_HTTPS','1')=='1'
        if self.production:
            try:entries=json.loads(os.environ['CUSTOMERIQ_PRINCIPALS'])
            except Exception:raise ValueError('Secure mode requires hashed principal configuration')
            if not isinstance(entries,list) or not entries:raise ValueError('No secure principals configured')
            ids=set();digests=set()
            for entry in entries:
                if set(entry)!={'id','role','token_sha256'} or entry['role'] not in ['reader','analyst','admin']:raise ValueError('Invalid principal configuration')
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',entry['id']) or entry['id'] in ids:raise ValueError('Invalid/duplicate principal identity')
                digest=entry['token_sha256']
                if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest) or digest in digests:raise ValueError('Invalid/duplicate credential digest')
                ids.add(entry['id']);digests.add(digest);self.principals.append(entry)
        capacity=int(os.getenv('CUSTOMERIQ_RATE_LIMIT','120'))
        if not 1<=capacity<=10000:raise ValueError('Invalid rate limit')
        self.limiter=TokenBuckets(capacity);self.failures=TokenBuckets(20);self.counters=Counter();self.lock=threading.RLock();self.last_hash='0'*64
        self.audit_path=Path(os.environ['CUSTOMERIQ_AUDIT_LOG']) if os.getenv('CUSTOMERIQ_AUDIT_LOG') else None
        if self.production and self.audit_path is None:raise ValueError('Secure mode requires an audit log destination')
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True,exist_ok=True)
            if self.audit_path.exists():
                for line in self.audit_path.read_text(encoding='utf-8').splitlines():
                    item=json.loads(line);digest=item.pop('event_hash')
                    if item['previous_hash']!=self.last_hash or hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=digest:raise ValueError('Audit chain integrity failure')
                    self.last_hash=digest
        if self.production:self.verify_artifacts()
    def verify_artifacts(self):
        from .config import HANDOFF,ROOT
        from .io import sha,read
        manifest=HANDOFF/'ARTIFACT_MANIFEST.json';expected=os.getenv('CUSTOMERIQ_MANIFEST_SHA256','')
        if not re.fullmatch('[0-9a-f]{64}',expected) or sha(manifest)!=expected:raise ValueError('Trusted release manifest pin missing or mismatched')
        entries={e['path']:e['sha256'] for e in read(manifest)['artifacts']}
        mandatory=['runs/v1/registry.json','runs/v1/calibrator.json','runs/v1/segment_registry.json','runs/v1/selection_freeze.json']
        mandatory.extend(p for p in entries if p.startswith('runs/v1/models/'))
        for name in mandatory:
            path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT) or name not in entries or sha(path)!=entries[name]:raise ValueError('Release artifact integrity failure')
    def identify(self,authorization):
        if not self.production:return Principal('local-development','admin')
        if not authorization or not authorization.startswith('Bearer '):return None
        token=authorization[7:]
        if not 32<=len(token)<=512:return None
        digest=hashlib.sha256(token.encode()).hexdigest();found=None
        for item in self.principals:
            if hmac.compare_digest(digest,item['token_sha256']):found=Principal(item['id'],item['role'])
        return found
    def permitted(self,principal,path,method):
        if path.startswith('/api/admin/'):return principal.role=='admin'
        if path.startswith(('/api/customer','/api/explainability')):return principal.role in ['analyst','admin']
        if method!='GET':return principal.role in ['analyst','admin']
        return True
    def audit(self,event,principal,path,status,request_id):
        # Store categories, never customer keys, query strings, tokens or payloads.
        category='/api/customer/{redacted}' if path.startswith('/api/customer/') else path.split('?')[0][:100]
        with self.lock:
            self.counters[f'{event}_{status}']+=1
            item={'utc':time.time(),'event':event,'principal':principal.identity if principal else 'anonymous','role':principal.role if principal else None,'path':category,'status':status,'request_id':request_id,'previous_hash':self.last_hash}
            digest=hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest();item['event_hash']=digest
            if self.audit_path:
                with self.audit_path.open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(item,separators=(',',':'))+'\n')
            logging.getLogger('customeriq.audit').info(json.dumps(item));self.last_hash=digest
    def guard(self,request):
        request_id=uuid.uuid4().hex;request.state.request_id=request_id
        host=request.headers.get('host','').split(':')[0].lower()
        if self.production and host not in self.allowed_hosts:return 400,'Unrecognized host'
        if self.production and self.require_https and request.url.scheme!='https' and request.url.path!='/health':return 400,'HTTPS required'
        if not request.url.path.startswith('/api/') or not self.production:return None
        peer=request.client.host if request.client else 'unknown'
        principal=self.identify(request.headers.get('authorization'));request.state.principal=principal
        if principal is None:
            code=401 if self.failures.allow(peer) else 429;self.audit('authentication_denied',None,request.url.path,code,request_id);return code,'Authentication required' if code==401 else 'Authentication attempts limited'
        if not self.limiter.allow(principal.identity):self.audit('rate_limited',principal,request.url.path,429,request_id);return 429,'Request rate exceeded'
        if not self.permitted(principal,request.url.path,request.method):self.audit('authorization_denied',principal,request.url.path,403,request_id);return 403,'Insufficient role'
        return None
