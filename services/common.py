"""Small shared HTTP helpers for the local SSCD services."""
import json
import os
from http.server import BaseHTTPRequestHandler
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def read_json(handler, max_bytes=32 * 1024 * 1024):
    size = int(handler.headers.get('Content-Length', '0'))
    if size < 0 or size > max_bytes:
        raise ValueError('Request body is too large')
    return json.loads(handler.rfile.read(size))


def send_json(handler, status, value):
    body = json.dumps(value, ensure_ascii=False).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def proxy_json(url, method='GET', value=None, timeout=30):
    body = None if value is None else json.dumps(value).encode('utf-8')
    req = Request(url, data=body, method=method,
                  headers={'Content-Type': 'application/json'} if body else {})
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b'{}')
    except HTTPError as exc:
        try: payload = json.loads(exc.read() or b'{}')
        except Exception: payload = {'detail': str(exc)}
        return exc.code, payload


class JsonHandler(BaseHTTPRequestHandler):
    server_version = 'SSCDService/1.0'

    def log_message(self, fmt, *args):
        print('%s - %s' % (self.address_string(), fmt % args), flush=True)

    def fail(self, status, message):
        send_json(self, status, {'error': str(message)})


def serve(handler, port, host='0.0.0.0'):
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer((host, int(port)), handler)
    print('listening on %s:%s' % (host, port), flush=True)
    server.serve_forever()
