"""Loopback-only SSH forwarding; credentials stay in the supplied external file."""
import argparse
import select
import socketserver

from remote import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-file", required=True)
    ap.add_argument("--port", type=int, required=True, help="SSH port")
    ap.add_argument("--local", type=int, required=True)
    ap.add_argument("--remote", type=int, required=True)
    args = ap.parse_args()
    ssh = connect(args.info_file, args.port)
    transport = ssh.get_transport()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            channel = transport.open_channel("direct-tcpip", ("127.0.0.1", args.remote), self.request.getpeername())
            try:
                while True:
                    ready, _, _ = select.select([channel, self.request], [], [], 60)
                    if self.request in ready:
                        block = self.request.recv(65536)
                        if not block:
                            break
                        channel.sendall(block)
                    if channel in ready:
                        block = channel.recv(65536)
                        if not block:
                            break
                        self.request.sendall(block)
            finally:
                channel.close()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server(("127.0.0.1", args.local), Handler) as server:
        print(f"Forwarding localhost:{args.local} to compute-node localhost:{args.remote}", flush=True)
        try:
            server.serve_forever()
        finally:
            ssh.close()


if __name__ == "__main__":
    main()
