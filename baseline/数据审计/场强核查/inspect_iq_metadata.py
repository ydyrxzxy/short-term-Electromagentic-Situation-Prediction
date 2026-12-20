from pathlib import Path
from collections import Counter
import struct,json,math


def scalar_stream(data):
    values=[]
    pos=0
    formats={0xca:'>f',0xcb:'>d',0xcc:'>B',0xcd:'>H',0xce:'>I',0xcf:'>Q',0xd0:'>b',0xd1:'>h',0xd2:'>i',0xd3:'>q'}
    while pos<len(data):
        code=data[pos];pos+=1
        if code<128:values.append(code)
        elif code>=224:values.append(code-256)
        elif code in (0xc2,0xc3):values.append(code==0xc3)
        elif code in formats:
            fmt=formats[code];values.append(struct.unpack_from(fmt,data,pos)[0]);pos+=struct.calcsize(fmt)
        else:raise ValueError(f'unsupported msgpack scalar {code:x}')
    return values

records=[]
for path in sorted(Path('/Volumes/T7 Shield/随州电磁态势实验数据/数据源2').rglob('*.wav')):
    row={'file':str(path)}
    try:
        with path.open('rb') as stream:
            stream.seek(36)
            if stream.read(4)!=b'prof':raise ValueError('no prof chunk')
            length=struct.unpack('<I',stream.read(4))[0]
            data=stream.read(length)
            if data[2:6]!=bytes.fromhex('8c22529b'):raise ValueError('wrong profile signature')
            row['protocol_version']=int.from_bytes(data[6:8],'big')
            size=int.from_bytes(data[64:66],'big')
            values=scalar_stream(data[66:66+size])
            row.update(center_frequency_hz=values[0],reference_level_dbm=values[1],profile_values=values)
            if stream.read(4)!=b'trig':raise ValueError('no trig chunk')
            chunk_size=int.from_bytes(stream.read(4),'little')
            trigger_size=int.from_bytes(stream.read(2),'big')
            stream.seek(trigger_size,1)
            state_size=int.from_bytes(stream.read(2),'big')
            stream.seek(state_size,1)
            scale,power,index=struct.unpack('>ffI',stream.read(12))
            row.update(trigger_bytes=trigger_size,device_state_bytes=state_size,
                       first_packet_scale_to_volts=scale,first_packet_max_power_dbm=power)
            if not math.isfinite(scale) or scale<=0 or not math.isfinite(power):raise ValueError('invalid scale/power')
            row['status']='decoded'
    except Exception as e:row.update(status='error',error=str(e))
    records.append(row)
Path('数据审计/场强核查/iq_metadata_decoded.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print(Counter(r['status'] for r in records))
print('protocol versions',Counter(r.get('protocol_version') for r in records))
print('profile scalar counts',Counter(len(r.get('profile_values',[])) for r in records))
print('sample',[{k:v for k,v in r.items() if k!='profile_values'} for r in records[:2]])
