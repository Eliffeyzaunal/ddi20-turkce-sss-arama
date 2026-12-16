"""Local FastAPI entry point. Default port avoids the previous Windows 8000 issue."""
import argparse
import uvicorn

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args()
    uvicorn.run('backend.main:app', host='127.0.0.1', port=a.port, log_level='info')
