"""Generate local credentials once; never print the generated secret."""
import json
import secrets
from pathlib import Path

def configure(root):
    root = Path(root)
    config = root/'infra/orthanc.json'
    env = root/'.env'
    if config.exists() or env.exists():
        raise SystemExit('Existing PACS configuration preserved. Use its credentials or restore configuration from backup.')
    password = secrets.token_urlsafe(32)
    config.parent.mkdir(exist_ok=True)
    config.write_text(json.dumps({'Name':'BoneScan research PACS','RemoteAccessAllowed':True,'AuthenticationEnabled':True,'RegisteredUsers':{'bonescan':password},'DicomAet':'BONESCAN','DicomPort':4242,'HttpPort':8042,'StorageDirectory':'/var/lib/orthanc/db','Plugins':['/usr/local/share/orthanc/plugins/'],'DicomWeb':{'Enable':True,'Root':'/dicom-web/'}},indent=2))
    env.write_text('BONESCAN_PACS_URL=http://127.0.0.1:8042/dicom-web\nBONESCAN_PACS_USER=bonescan\nBONESCAN_PACS_PASSWORD='+password+'\n')
    print('Created local Orthanc configuration. Start with: docker compose -f infra/compose.yaml up -d')

if __name__ == '__main__':
    configure(Path(__file__).resolve().parent)
