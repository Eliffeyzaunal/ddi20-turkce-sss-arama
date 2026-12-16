"""Run a local protected Product Edition instance (single worker)."""
import argparse
import os
import secrets

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--container', action='store_true', help='Bind inside a container only; publish to loopback on host.')
    a = p.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    token = os.environ.get('DDI_ADMIN_TOKEN') or secrets.token_urlsafe(32)
    if len(token) < 24:
        raise SystemExit('DDI_ADMIN_TOKEN must contain at least 24 characters.')
    from backend.product_app import create_product_app
    import uvicorn
    print('\nDDI-20 Knowledge Workspace | Product Edition', flush=True)
    print('URL: http://127.0.0.1:%d' % a.port, flush=True)
    # Secret displayed to local console only when generated; never returned by API.
    if not os.environ.get('DDI_ADMIN_TOKEN'):
        print('LOCAL ADMIN TOKEN (copy to Administration panel): '+token, flush=True)
    else:
        print('Using administrator token from DDI_ADMIN_TOKEN.', flush=True)
    print('Local demo. Access logs disabled. One model worker, two in-flight heavy requests.', flush=True)
    uvicorn.run(create_product_app(token), host='0.0.0.0' if a.container else '127.0.0.1', port=a.port,
                access_log=False, proxy_headers=False, log_level='warning', limit_concurrency=64, timeout_keep_alive=5)
