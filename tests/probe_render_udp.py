# Listens on RocketSimVis's UDP port like the real panel would, summarizes incoming packets
import json
import socket
import time

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 9273))
sock.settimeout(20)

t0 = time.perf_counter()
count = 0
first = None
lastBall = None
lastCar = None
lastControls = None
ballMoved = 0
carMoved = 0
controlsChanges = 0
errors = []
while time.perf_counter() - t0 < 15:
    try:
        data, addr = sock.recvfrom(65535)
    except socket.timeout:
        print("TIMEOUT: no packets received in 20s")
        break
    count += 1
    try:
        packet = json.loads(data.decode())
    except Exception as e:
        errors.append(f"json decode: {e}")
        continue
    if first is None:
        first = packet
        print(f"first packet keys: {sorted(packet.keys())}")
        print(f"cars: {len(packet.get('cars', []))}, gamemode: {packet.get('gamemode')}")
        if packet.get("cars"):
            print(f"car0 keys: {sorted(packet['cars'][0].keys())}")
        if "rewards" in packet:
            r = packet["rewards"]
            print(f"rewards names: {r.get('names')}, weights: {r.get('weights')}, step: {r.get('step')}")
    ballPos = packet["ball_phys"]["pos"]
    car0 = packet["cars"][0]["phys"]["pos"] if packet["cars"] else None
    controls = packet["cars"][0]["controls"] if packet["cars"] else None
    if lastBall is not None and sum(abs(a - b) for a, b in zip(ballPos, lastBall)) > 1:
        ballMoved += 1
    if lastCar is not None and car0 is not None and sum(abs(a - b) for a, b in zip(car0, lastCar)) > 1:
        carMoved += 1
    if controls != lastControls:
        controlsChanges += 1
    lastBall, lastCar, lastControls = ballPos, car0, controls

print(f"\npackets in 15s: {count} ({count / 15:.1f}/s, expect ~{120/8/1.2:.1f})")
print(f"ball moved: {ballMoved}, car0 moved: {carMoved}, controls changed: {controlsChanges}")
if errors:
    print(f"decode errors: {errors[:3]} (total {len(errors)})")
