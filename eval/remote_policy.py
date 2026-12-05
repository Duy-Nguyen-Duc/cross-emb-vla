# Policy server/client over multiprocessing.connection (stdlib only), so baselines run in their own environments and
# the benchmark drivers talk to them without extra dependencies (server example: baselines/gr00t/server.py).
# Request: robot key (panda / xarm6 / widowxai, rs_panda / ...), image + wrist [256, 256, 3] uint8, state [8] = tcp xyz,
# quat wxyz, gripper openness, instruction, seed (per-request RNG), n (actions wanted).
# Reply: actions [n, action_dim] in the dataset's action space (delta end-effector commands), info on the first call.
import os
import threading
import time
from multiprocessing.connection import Client, Listener

AUTHKEY = os.environ.get('REMOTE_POLICY_KEY', 'kgraph-baselines').encode()


def parse_address(s):
    host, port = s.rsplit(':', 1)
    return host, int(port)


class RemotePolicyClient:
    def __init__(self, address, robot, timeout=1800):
        t0 = time.time()
        while True:
            try:
                self.conn = Client(parse_address(address), authkey=AUTHKEY)
                break
            except (ConnectionRefusedError, OSError):
                if time.time() - t0 > timeout:
                    raise
                time.sleep(10)
        self.robot = robot
        self.conn.send(dict(cmd='info'))
        self.info = self.conn.recv()

    def predict(self, image, wrist, state, instruction, seed, n):
        self.conn.send(dict(cmd='infer', robot=self.robot, image=image, wrist=wrist, state=state,
                            instruction=instruction, seed=int(seed), n=int(n)))
        r = self.conn.recv()
        if 'error' in r:
            raise RuntimeError(f"remote policy: {r['error']}")
        return r['actions']


def serve(handler, info, port, host='127.0.0.1'):
    """handler(request) -> actions; one GPU, so requests from all evaluator workers are serialised."""
    lock = threading.Lock()

    def session(conn):
        try:
            while True:
                req = conn.recv()
                if req.get('cmd') == 'info':
                    conn.send(info)
                    continue
                try:
                    with lock:
                        conn.send(dict(actions=handler(req)))
                except Exception as e:   # report to the worker instead of dropping the connection
                    import traceback
                    traceback.print_exc()
                    conn.send(dict(error=repr(e)))
        except EOFError:
            pass
        finally:
            conn.close()

    with Listener((host, port), authkey=AUTHKEY) as ls:
        print(f'serving on {host}:{port}', flush=True)
        while True:
            threading.Thread(target=session, args=(ls.accept(),), daemon=True).start()
