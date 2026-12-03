"""Generated traffic, everyday-life, sports, and ISE sampling populations."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

COMMUNITY_CASES=['traffic','order_picking','checkout','home_energy','commuting','basketball_sampling','soccer_sampling','tennis_sampling']
DEFINITIONS={
 'traffic':dict(title='Waiting at a traffic signal',category='Traffic engineering',variable='Vehicle delay at the intersection',units='seconds',unit_name='One vehicle',
  plain_population='960 vehicles observed at a four-way intersection during selected morning, midday, and evening periods. Each recorded value is the time one vehicle waits before crossing.',
  group_explanation='The four approaches are North, East, South, and West. A monitoring visit is 20 consecutive vehicles on one approach during one observation period.',
  collection_explanation='Each colored cell represents a vehicle. Rows are road approaches; columns follow the vehicles in arrival order on that approach.',
  stratum_label='Time of day',cluster_label='Monitoring visit',visual='traffic',default_method='Stratified (proportional allocation)',
  x_title='Vehicle arrival number on this approach',y_title='Road approach',mechanism='Time-of-day and road-approach effects plus right-skewed gamma waiting times; each monitoring visit shares a congestion effect.'),
 'order_picking':dict(title='Warehouse order-picking time',category='Engineering & construction',variable='Order-picking time',units='minutes',unit_name='One completed order',
  plain_population='1,200 completed warehouse orders from five picking zones and four work shifts. A worker picks 60 orders in each zone during each shift. The recorded value is minutes spent picking one order.',
  group_explanation='A zone is a real storage aisle area. A worker-shift group contains the 60 orders completed by that zone’s picker during one shift.',
  collection_explanation='Each row represents a zone and shift, such as Zone A — morning. Each colored cell is one completed order in that row.',
  stratum_label='Picking zone',cluster_label='Worker and shift',visual='order_picking',default_method='Stratified (proportional allocation)',
  x_title='Order completed during this shift',y_title='Zone and shift',mechanism='Zone travel times, shared worker-shift efficiency, and gamma picking/handling times create right-skewed order durations.'),
 'checkout':dict(title='Grocery checkout waiting time',category='Everyday life',variable='Time waiting to begin checkout',units='minutes',unit_name='One shopper',
  plain_population='1,800 shoppers joining six supermarket checkout lanes over 30 days. The recorded value is how long each shopper waits before service begins.',
  group_explanation='There are two self-checkout lanes, two express lanes, and two standard lanes. A day groups all shoppers recorded on the same calendar day.',
  collection_explanation='Rows are the six checkout lanes. Columns show shoppers in arrival order within a lane. Warmer colors show longer waits.',
  stratum_label='Checkout type',cluster_label='Shopping day',visual='checkout',default_method='Stratified (proportional allocation)',
  x_title='Shopper arrival number in this lane',y_title='Checkout lane',mechanism='Checkout-type differences, busy-day effects, and lognormal positive waiting times.'),
 'home_energy':dict(title='Household electricity use',category='Everyday life',variable='Monthly household electricity use',units='kWh',unit_name='One household',
  plain_population='1,200 households in a model town. Each household contributes its electricity use for one month. The town includes apartments, row houses, and detached houses.',
  group_explanation='Housing type forms the strata. Each residential block contains 25 nearby homes, giving 48 blocks in the town.',
  collection_explanation='Each cell is one household. The diagram places homes on a street grid; outlined homes are those included in the sample.',
  stratum_label='Housing type',cluster_label='Residential block',visual='home_energy',default_method='Two-stage (groups then units)',
  x_title='House position along the street',y_title='Street',mechanism='Housing-type differences, shared block effects, and lognormal household electricity consumption.'),
 'commuting':dict(title='Daily travel time to work',category='Everyday life',variable='One-way commute time',units='minutes',unit_name='One commuter',
  plain_population='1,000 people traveling from home to work on a model weekday. Each contributes their one-way travel time. Travel modes are walking, bicycle, bus, and car.',
  group_explanation='Travel mode forms the strata. A residential block contains 25 commuters, allowing sampling homes in selected blocks.',
  collection_explanation='Each colored home represents one commuter. The color shows travel time; the recorded table also identifies travel mode.',
  stratum_label='Travel mode',cluster_label='Residential block',visual='commuting',default_method='Stratified (proportional allocation)',
  x_title='Home position along the street',y_title='Residential street',mechanism='Travel-mode differences, shared neighborhood effects, and positive lognormal travel times.'),
 'basketball_sampling':dict(title='Basketball player points per game',category='Sports',variable='Points scored by a player in one game',units='points',unit_name='One player-game',
  plain_population='15 fictional basketball players, each with 60 recorded games: 900 player-game results. One observation is the points scored by one player in one game.',
  group_explanation='A player forms a stratum. A game date groups the 15 player results from that date. Player names and scores are generated for this lab.',
  collection_explanation='Rows are players and columns are games. Each colored cell is a player’s points in one game.',
  stratum_label='Player',cluster_label='Game date',visual='basketball_sampling',default_method='Stratified (proportional allocation)',
  x_title='Game number',y_title='Player',mechanism='Player-specific scoring means, shared game pace, and Poisson scoring with independent gamma form multipliers.'),
 'soccer_sampling':dict(title='Soccer passing distance',category='Sports',variable='Distance traveled by a completed pass',units='metres',unit_name='One completed pass',
  plain_population='960 completed passes in a fictional soccer training program. Each observation is the distance between the start and end of a pass on a 105 m × 68 m field.',
  group_explanation='The starting area is defensive, midfield, or attacking. A practice group contains 40 consecutive passes.',
  collection_explanation='Dots show where passes started, with color indicating distance. The animation traces a pass to its recorded endpoint.',
  stratum_label='Starting field area',cluster_label='Practice group',visual='soccer_sampling',default_method='Stratified (proportional allocation)',
  x_title='Distance along field (m)',y_title='Distance across field (m)',mechanism='A mixture of frequent short passes and occasional long passes; endpoints remain inside the field, and values are actual Euclidean distances between generated coordinates.'),
 'tennis_sampling':dict(title='Tennis serve speed',category='Sports',variable='Serve speed',units='km/h',unit_name='One serve',
  plain_population='12 fictional tennis players each complete 50 serves, giving 600 serves. The recorded value is the speed of one serve.',
  group_explanation='Each player forms a stratum. A practice session contains ten serves by the same player.',
  collection_explanation='Rows are players and columns are serve numbers. Each colored cell represents one serve, with faster serves shown in different colors.',
  stratum_label='Player',cluster_label='Practice session',visual='tennis_sampling',default_method='Simple random (without replacement)',
  x_title='Serve number for this player',y_title='Player',mechanism='Player-specific normal serve-speed distributions plus session effects. All speeds are positive and generated for teaching.')}


def generate_community_population(case,config=None):
 if case not in DEFINITIONS:raise ValueError('Unknown community scenario.')
 c={'seed':2026,'between_scale':1.,'noise_scale':1.,**(config or {})}
 b=float(c['between_scale']);w=float(c['noise_scale'])
 if not 0<=b<=2 or not .25<=w<=2:raise ValueError('Population variation settings are outside the allowed range.')
 rng=np.random.default_rng(int(c['seed']));rows=[];meta=dict(DEFINITIONS[case])
 def add(value,stratum,cluster,x,y,x_label,y_label,**extra):
  i=len(rows);rows.append(dict(unit_id=f'{case}-{i+1:04d}',source_row=i+1,value=float(value),stratum=str(stratum),cluster=str(cluster),x=x,y=y,x_label=str(x_label),y_label=str(y_label),order=i,**extra))
 if case=='traffic':
  names=['North','East','South','West'];times=['Morning 07:00','Morning 08:00','Midday 12:00','Evening 17:00']
  for period in range(12):
   band=period//3
   for a,name in enumerate(names):
    congestion=np.exp(rng.normal(0,.14*b))
    for j in range(20):
     mean=max(5.,32+b*([5,23,-12,16][band]+[-4,3,0,6][a]))
     value=rng.gamma(2/w,mean*w/2)*congestion
     k=period*20+j+1
     add(value,times[band],f'{name} visit {period+1:02d}',k,a,k,name,approach=name,observation_period=period+1,vehicle_in_visit=j+1)
 elif case=='order_picking':
  shifts=['Morning','Afternoon','Evening','Night']
  for z in range(5):
   for shift,name in enumerate(shifts):
    effect=np.exp(rng.normal(0,.12*b))
    for j in range(60):
     mean=max(.8,4+b*([-.7,-.3,0,.5,1.1][z]+[0,.2,.6,.3][shift]))
     value=(1+rng.gamma(2/w,(mean-1)*w/2))*effect
     add(value,f'Zone {"ABCDE"[z]}',f'Picker {z+1} — {name}',j+1,z*4+shift,j+1,f'Zone {"ABCDE"[z]} — {name}',zone=z+1,shift=name,picker=z+1)
 elif case=='checkout':
  types=['Self checkout','Self checkout','Express','Express','Standard','Standard'];daily=rng.normal(0,.12*b,30)
  for day in range(30):
   for lane in range(6):
    mean=max(.5,4+b*([-1,-1,-2,-2,2,2][lane]))
    for j in range(10):
     value=rng.lognormal(np.log(mean)-.5*(.6*w)**2,.6*w)*np.exp(daily[day]);k=day*10+j+1
     add(value,types[lane],f'Day {day+1:02d}',k,lane,k,f'Lane {lane+1} · {types[lane]}',day=day+1,lane=lane+1)
 elif case in ['home_energy','commuting']:
  N=1200 if case=='home_energy' else 1000;blocks=rng.normal(0,.1*b,N//25)
  if case=='home_energy':labels=np.repeat(['Apartment','Row house','Detached house'],[400,450,350]);rng.shuffle(labels);means={'Apartment':350,'Row house':550,'Detached house':850};center=550.;sigma=.3*w
  else:labels=np.repeat(['Walk','Bicycle','Bus','Car'],[150,200,300,350]);rng.shuffle(labels);means={'Walk':15,'Bicycle':22,'Bus':38,'Car':32};center=28.;sigma=.35*w
  for i,label in enumerate(labels):
   mean=max(.1,center+b*(means[label]-center));value=rng.lognormal(np.log(mean)-.5*sigma*sigma,sigma)*np.exp(blocks[i//25])
   add(value,label,f'Block {i//25+1:02d}',i%40+1,i//40,i%40+1,f'Street {i//40+1}',home_number=i+1)
 elif case=='basketball_sampling':
  pace=rng.lognormal(-.5*.08**2,.08,60)
  for player in range(15):
   mean=max(3.,18+b*(8+player*1.4-18))
   for game in range(60):
    form=rng.gamma(5/w, w/5);score=rng.poisson(mean*pace[game]*form)
    add(score,f'Player {player+1:02d}',f'Game {game+1:02d}',game+1,player,game+1,f'Player {player+1:02d}',player=player+1,game=game+1)
 elif case=='soccer_sampling':
  for i in range(960):
   zone=i%3;x=float(rng.uniform(zone*35,(zone+1)*35));y=float(rng.uniform(0,68))
   length=rng.gamma(2,5*w)+(25*b if rng.random()<.17 else 0);angle=rng.uniform(-np.pi,np.pi)
   ex=float(np.clip(x+length*np.cos(angle),0,105));ey=float(np.clip(y+length*np.sin(angle),0,68))
   distance=float(np.hypot(ex-x,ey-y))
   add(distance,['Defensive third','Midfield','Attacking third'][zone],f'Practice {i//40+1:02d}',x,y,round(x,1),round(y,1),end_x=ex,end_y=ey)
 else:
  for player in range(12):
   for session in range(5):
    effect=rng.normal(0,3*b)
    for j in range(10):
     speed=max(70.,180+b*(-20+player*4)+effect+rng.normal(0,9*w));k=session*10+j+1
     add(speed,f'Player {player+1:02d}',f'Player {player+1:02d} session {session+1}',k,player,k,f'Player {player+1:02d}',player=player+1,serve=k)
 f=pd.DataFrame(rows);recipe={'case':case,'generator_version':1,'numpy_version':np.__version__,**c}
 meta.update(data_kind='generated',file=case+'.csv',population_size=len(f),population=meta['plain_population'],layout=meta['collection_explanation'],
  question=meta['plain_population'],recommended=meta['default_method'],source='Generated teaching population; no observed public or athlete data.',
  source_url='https://www150.statcan.gc.ca/n1/edu/power-pouvoir/ch13/prob/5214899-eng.htm',download_url='',
  license='Generated by the application for classroom use.',preprocessing=meta['mechanism'],model_parameters=recipe,
  collected='Generated',raw_sha256=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
  csv_sha256=hashlib.sha256(f.to_csv(index=False).encode()).hexdigest())
 return f,meta


def write_community_defaults(directory=None):
 root=Path(directory) if directory else Path(__file__).parent/'sampling_data';catalog=json.loads((root/'sources.json').read_text())
 for case in COMMUNITY_CASES:
  f,m=generate_community_population(case);f.to_csv(root/m['file'],index=False);catalog[case]=m
 (root/'sources.json').write_text(json.dumps(catalog,indent=2,ensure_ascii=False))

if __name__=='__main__':write_community_defaults()
