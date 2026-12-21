"""Runs inside the sandbox: listen on 127.0.0.1 and pass each connection to the relay's Unix socket, then
run the agent command. Kept as a string because it is passed to `python -c` in the sandbox."""

BRIDGE = r"""
import os, socket, subprocess, sys, threading
port, sock, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
def pump(a, b):
    try:
        while (data := a.recv(65536)):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
def serve(server):
    while True:
        client, _ = server.accept()
        upstream = socket.socket(socket.AF_UNIX)
        try:
            upstream.connect(sock)
        except OSError:  # drop this connection, keep serving the next one
            client.close()
            upstream.close()
            continue
        for pair in ((client, upstream), (upstream, client)):
            threading.Thread(target=pump, args=pair, daemon=True).start()
server = socket.create_server(("127.0.0.1", port))
threading.Thread(target=serve, args=(server,), daemon=True).start()
sys.exit(subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode)
"""
