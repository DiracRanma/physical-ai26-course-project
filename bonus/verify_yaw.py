"""Run with the course repository and R68 training directory as arguments."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
from rdflib import Graph,Namespace,RDF,RDFS,OWL,Literal
from pyshacl import validate
repo,training=map(Path,sys.argv[1:])
cp=Namespace('http://taica.course/cp/ontology#')
y=Namespace('urn:nchu:yaw:')
g=Graph().parse(repo/'packages/data_verification/src/data_verification/axes/object_pose/ontology.ttl')
g.bind('y',y)
g.add((y.BoundedYawAxis,RDFS.subClassOf,cp.ObjectPoseAxis))
g.add((y.audit,RDF.type,y.BoundedYawAxis))
shapes=Graph().parse(Path(__file__).with_name('yaw.ttl'))
counts=Counter()
clips=json.loads((training/'clip-manifest.json').read_text())['clips']
assert len(clips)==len({c['dir'] for c in clips})==10
for c in clips:
 d=training/'expert-clips'/c['dir']
 assert c['sha256'], 'missing file checksums'
 for name,h in c['sha256'].items():
  assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h,name
 r=json.loads((d/'result.json').read_text()); k=c['target_color']; p=r['proof']
 assert k==r['target_color'] and c['expert_frames']==r['expert_frames'] and c['yaw_deg']==p['measured_yaw_deg']
 a=r['object_start_yaw_measured_deg'][k]
 node=y[c['dir']];g.add((y.audit,y.clip,node));g.add((node,RDF.type,y.Clip))
 for key,value in dict(color=k,startYaw=a,proofYaw=c['yaw_deg'],frames=c['expert_frames'],sent=p['policy_close_sent'],takeover=p['takeover_tick'],close=r['expert_first_close_tick'],accepted=r['accepted'],peak=r['peak_lift_mm']).items():
  g.add((node,y[key],Literal(value)))
 counts[c['source'],k,'+' if a>=0 else '-']+=1
assert len(set(g.subjects(RDF.type,y.Clip)))==len(clips)==10
assert sum(c['expert_frames'] for c in clips)==2311
g.serialize('audit.ttl',format='turtle')
ok,report,msg=validate(g,shacl_graph=shapes)
report.serialize('findings.ttl',format='turtle')
print(msg,counts,sum(c['expert_frames'] for c in clips))
assert ok
for prop,bad in [(y.startYaw,26.0),(y.sent,True),(y.close,0)]:
 test=Graph()+g;test.set((node,prop,Literal(bad)))
 assert not validate(test,shacl_graph=shapes)[0]
print('All three negative controls rejected')
