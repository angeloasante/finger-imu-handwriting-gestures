import asyncio, time, sys, collections
from tapsdk import connect, InputModeRaw, InputModeController
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity
c=collections.Counter(); first={}; ts=collections.defaultdict(list); vals=collections.defaultdict(list)
def on_raw(i, packets):
    for p in packets:
        c[p["type"]]+=1; first.setdefault(p["type"], p); ts[p["type"]].append(p["ts"]); vals[p["type"]].append(p["payload"])
async def main():
    async with await connect() as sdk:
        sdk.register_raw_data_events(on_raw)
        await sdk.start()
        await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4, imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
        t=time.time(); await asyncio.sleep(float(sys.argv[1])); dt=time.time()-t
        await sdk.set_input_mode(InputModeController())
        for k in c: print(k, c[k], "packets", round(c[k]/dt), "per second; device clock span ms", ts[k][-1]-ts[k][0], "sample", first[k])
        for k,v in vals.items():
            cols=list(zip(*v)); print(k,"min/max per channel",[(round(min(x)),round(max(x))) for x in cols]); nz=sum(1 for r in v if any(r)); print(k,"non-zero samples",nz,"of",len(v))
        if not c: print("no raw data arrived")
asyncio.run(main())
