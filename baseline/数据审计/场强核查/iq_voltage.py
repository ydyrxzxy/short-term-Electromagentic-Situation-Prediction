"""Read receiver I/Q in volts from the audited T7 SAStudio4 version-2 files."""
from pathlib import Path
import struct

import numpy as np


def read_voltage_packet(path, packet_index):
    """Return the two voltage components and the instrument's optional peak-power reading."""
    if packet_index < 0:
        raise IndexError(packet_index)
    path = Path(path)
    with path.open('rb') as stream:
        head = stream.read(408)
        if (head[:4] != b'RIFF' or head[8:16] != b'WAVEfmt ' or
                head[36:40] != b'prof' or head[46:52] != bytes.fromhex('8c22529b0002') or
                head[400:404] != b'trig' or struct.unpack_from('<HH', head, 20) != (1, 2) or
                struct.unpack_from('<HH', head, 32) != (4, 16)):
            raise ValueError('文件布局与已核查的双通道16位IQ格式不一致')
        trig_bytes = struct.unpack_from('<I', head, 404)[0]
        data_header = 408 + trig_bytes
        stream.seek(data_header)
        kind, data_bytes = struct.unpack('<4sI', stream.read(8))
        if kind != b'data' or data_header + 8 + data_bytes > path.stat().st_size:
            raise ValueError('波形块不完整')

        # The packet size comes from StreamInfo, even when its planned count
        # differs from the recorded count. Decode the scalar profile in place.
        fmt = {0xca:'f', 0xcb:'d', 0xcc:'B', 0xcd:'H', 0xce:'I', 0xcf:'Q',
               0xd0:'b', 0xd1:'h', 0xd2:'i', 0xd3:'q'}
        pos, values = 110, []
        end = pos + int.from_bytes(head[108:110], 'big')
        if end > 400:
            raise ValueError('profile长度异常')
        while pos < end:
            code = head[pos]
            pos += 1
            if code < 128 or code >= 224:
                values.append(code if code < 128 else code - 256)
            elif code in (0xc2, 0xc3):
                values.append(code == 0xc3)
            elif code in fmt:
                values.append(struct.unpack_from('>'+fmt[code], head, pos)[0])
                pos += struct.calcsize('>'+fmt[code])
            else:
                raise ValueError('未知profile字段类型')
        if pos != end or len(values) != 50:
            raise ValueError('profile与已核查版本不一致')
        packet_bytes = values[-2]
        if packet_bytes <= 0 or packet_bytes % 4 or data_bytes % packet_bytes:
            raise ValueError('波形包长度异常')
        if packet_index >= data_bytes // packet_bytes:
            raise IndexError(packet_index)
        record_size = 405
        offset = 408 + packet_index * record_size
        if offset + record_size > data_header:
            raise ValueError('缺少对应包元数据')
        stream.seek(offset)
        record = stream.read(record_size)
        if record[:2] != b'\x01Q' or record[339:341] != b'\x004':
            raise ValueError('包元数据布局不一致')
        scale, power = struct.unpack_from('>ff', record, 393)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('无效电压系数')
        stream.seek(data_header + 8 + packet_index * packet_bytes)
        raw = stream.read(packet_bytes)
        if len(raw) != packet_bytes:
            raise ValueError('波形包截断')
    voltage = np.frombuffer(raw, dtype='<i2').reshape(-1, 2).astype('float64') * scale
    return voltage, (power if np.isfinite(power) else None)
