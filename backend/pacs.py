"""One configured server-side DICOMweb connection; no browser-supplied URLs."""
import os
import re
from contextlib import contextmanager
import httpx

def uid(value):
    if len(value) > 64 or not re.fullmatch(r'[0-9]+(?:\.[0-9]+)*', value):
        raise ValueError('Invalid DICOM UID')
    return value

class PacsClient:
    def __init__(self):
        self.url = os.getenv('BONESCAN_PACS_URL', 'http://127.0.0.1:8042/dicom-web').rstrip('/')
        self.auth = (os.getenv('BONESCAN_PACS_USER', 'bonescan'), os.getenv('BONESCAN_PACS_PASSWORD', ''))

    @contextmanager
    def client(self):
        if not self.auth[1]:
            raise ValueError('Orthanc is not configured. Run setup_pacs.py first.')
        with httpx.Client(auth=self.auth, timeout=30, follow_redirects=False, trust_env=False) as client:
            yield client

    def query(self, path, params=None):
        with self.client() as client:
            response = client.get(self.url + path, params=params, headers={'Accept': 'application/dicom+json'})
            response.raise_for_status()
            return response.json()

    def retrieve(self, study, series, instance):
        from email.parser import BytesParser
        from email.policy import default
        path = f'/studies/{uid(study)}/series/{uid(series)}/instances/{uid(instance)}'
        with self.client() as client:
            with client.stream('GET', self.url + path, headers={'Accept': 'multipart/related; type="application/dicom"'}) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data) > 26*1024*1024:
                        raise ValueError('Retrieved instance exceeds the input limit')
                mime = response.headers.get('content-type', '')
        if mime.startswith('application/dicom'):
            return bytes(data)
        message = BytesParser(policy=default).parsebytes(f'Content-Type: {mime}\r\nMIME-Version: 1.0\r\n\r\n'.encode() + data)
        parts = list(message.iter_parts())
        if len(parts) != 1:
            raise ValueError('Expected one DICOM instance from PACS')
        return parts[0].get_payload(decode=True)

    def store(self, objects):
        boundary = 'bonescan-dicom-boundary'
        body = b''.join(f'--{boundary}\r\nContent-Type: application/dicom\r\n\r\n'.encode() + obj + b'\r\n' for obj in objects) + f'--{boundary}--\r\n'.encode()
        with self.client() as client:
            response = client.post(self.url + '/studies', content=body, headers={'Content-Type': f'multipart/related; type="application/dicom"; boundary={boundary}', 'Accept': 'application/dicom+json'})
            response.raise_for_status()
            result = response.json()
            if result.get('00081198', {}).get('Value'):
                raise ValueError('PACS rejected one or more derived instances')
            if len(result.get('00081199', {}).get('Value', [])) != len(objects):
                raise ValueError('PACS did not acknowledge every derived instance')
            return result
