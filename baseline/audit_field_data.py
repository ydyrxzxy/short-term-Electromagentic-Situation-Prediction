"""按文件类型核查整个原始数据包的物理量和标定元数据，保留可复核证据。"""
from pathlib import Path
from collections import Counter
import csv
import json
import re
import struct
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path('/Volumes/T7 Shield/随州电磁态势实验数据')
OUTPUT = Path(__file__).parent / '数据审计/场强核查'
PATTERN = re.compile(r'场强|电场|天线|校准|标定|补偿|馈线|电缆|增益|[uμµ]?V\s*/\s*m|dBV|antenna|calibrat|field.?strength|cable.?loss|transducer', re.I)


def excerpts(text):
    return [text[max(0,m.start()-90):m.end()+120] for m in PATTERN.finditer(text)]


def wave_metadata(path):
    chunks = []
    with path.open('rb') as handle:
        signature = handle.read(12)
        if signature[:4] != b'RIFF' or signature[8:] != b'WAVE':
            return {'unsupported_header': signature.hex()}
        while handle.tell() + 8 <= path.stat().st_size:
            raw = handle.read(8)
            kind, size = struct.unpack('<4sI', raw)
            position = handle.tell()
            if position + size > path.stat().st_size:
                chunks.append({'error': 'truncated_chunk', 'kind': kind.hex(), 'size': size})
                break
            entry = {'kind': kind.decode('ascii', errors='replace'), 'size': size, 'offset': position}
            if kind != b'data':
                content = handle.read(min(size,4096))
                entry['metadata_prefix_bytes'] = len(content)
                entry['metadata_truncated'] = len(content) < size
                entry['hex'] = content.hex()
                entry['printable_strings'] = [v.decode('ascii') for v in re.findall(rb'[ -~]{5,}', content)]
                if kind == b'fmt ' and size >= 16:
                    entry['format'] = dict(zip(['encoding','channels','sample_rate','byte_rate','block_align','bits'], struct.unpack('<HHIIHH',content[:16])))
            chunks.append(entry)
            handle.seek(position + size + size % 2)
    return {'chunks': chunks}


def spreadsheet(path):
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as handle:
        strings = []
        if 'xl/sharedStrings.xml' in handle.namelist():
            root = ET.fromstring(handle.read('xl/sharedStrings.xml'))
            strings = [''.join(t.text or '' for t in cell.findall('.//s:t', ns)) for cell in root]
        cells = []
        for name in handle.namelist():
            if re.match(r'xl/worksheets/sheet\d+\.xml$', name):
                root = ET.fromstring(handle.read(name))
                for cell in root.findall('.//s:c', ns):
                    value = cell.find('s:v', ns)
                    text = value.text if value is not None else ''.join(t.text or '' for t in cell.findall('.//s:t',ns))
                    if cell.get('t') == 's' and text is not None:
                        text = strings[int(text)]
                    cells.append({'sheet':name,'cell':cell.get('r'),'value':text})
        return {'cells':len(cells),'headers':strings[:20],
                'matches':[c for c in cells if PATTERN.search(str(c['value']))]}


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    metadata = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.name.startswith('._'):
            continue
        record = {'path':str(path),'bytes':path.stat().st_size,'extension':path.suffix.lower()}
        inventory.append(record)
        ext = path.suffix.lower()
        item = {'path':str(path)}
        if ext == '.xml':
            try:
                root = ET.parse(path).getroot()
                item['fields'] = {e.tag:e.text for e in root if e.tag != 'PreviewTrace'}
            except ET.ParseError as error:
                item['parse_error'] = str(error)
            item['matches'] = excerpts(path.read_text(errors='replace'))
        elif ext == '.wav':
            item.update(wave_metadata(path))
        elif ext == '.txt':
            found = []
            with path.open('rb') as handle:
                prefix = handle.read(200)
                item['header'] = prefix.decode(errors='replace')
                handle.seek(0)
                tail = b''
                while block := handle.read(4*1024*1024):
                    text = (tail + block).decode('utf-8', errors='replace')
                    found.extend(excerpts(text))
                    tail = block[-256:]
            item['matches'] = found
            item['scan'] = 'all_bytes_text_scan'
        elif ext == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                item['columns'] = reader.fieldnames
                item['rows'] = sum(1 for _ in reader)
        elif ext in ('.iq','.shr'):
            with path.open('rb') as handle:
                header = handle.read(472)
            item['header_hex'] = header.hex()
            item['header_strings'] = [v.decode('ascii') for v in re.findall(rb'[ -~]{5,}',header)]
            item['scan'] = 'binary_header_only; payload_and_unknown_fields_not_fully_decoded'
        elif ext == '.zip':
            with zipfile.ZipFile(path) as handle:
                item['members'] = [{'name':i.filename,'size':i.file_size} for i in handle.infolist()]
        else:
            item['scan'] = 'separate_document_video_or_archive_audit'
        metadata.append(item)
    for path in sorted((Path(__file__).parent/'数据审计/源4').rglob('*')):
        if path.suffix.lower() == '.xlsx':
            metadata.append({'path':str(path),**spreadsheet(path)})
        elif path.suffix.lower() == '.sql':
            text = path.read_text(errors='replace')
            metadata.append({'path':str(path),'matches':excerpts(text),
                'tables':re.findall(r'CREATE TABLE `([^`]+)`',text),
                'electric_terms':re.findall(r'.{0,40}(?:电平|幅度|场强|dB.?V).{0,100}',text)[:80]})
        elif path.suffix.lower() == '.zip':
            with zipfile.ZipFile(path) as handle:
                metadata.append({'path':str(path),'member_types':dict(Counter(Path(n).suffix.lower() for n in handle.namelist() if not n.endswith('/')))})
    (OUTPUT/'inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))
    (OUTPUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print('files',len(inventory),'bytes',sum(i['bytes'] for i in inventory),'metadata_entries',len(metadata),flush=True)
    print('types',dict(Counter(i['extension'] for i in inventory)),flush=True)

if __name__ == '__main__':
    run()
