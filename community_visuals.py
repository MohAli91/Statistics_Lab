"""Animated illustrations and population maps for everyday and sports cases."""
import html
import numpy as np
import plotly.graph_objects as go
import streamlit.components.v1 as components
from engineering_visuals import _color


def scene_html(pop,meta,sample=None):
 case=meta['model_parameters']['case'];row=pop.iloc[0] if sample is None or sample.empty else sample.iloc[-1];items=[]
 if case=='traffic':
  items=['<rect x="0" y="85" width="900" height="75" fill="#475569"/><rect x="390" width="120" height="240" fill="#475569"/><path d="M0 122 H900 M450 0 V240" stroke="white" stroke-width="3" stroke-dasharray="15 12"/>']
  for x,y in [(350,60),(530,170)]:items.append(f'<rect x="{x}" y="{y}" width="20" height="48" rx="5" fill="#0f172a"/><circle cx="{x+10}" cy="{y+12}" r="6" fill="#ef4444"/><circle class="signal" cx="{x+10}" cy="{y+35}" r="6" fill="#22c55e"/>')
  for j in range(7):items.append(f'<g class="car" style="animation-delay:-{j*.6}s"><rect x="{40+j*65}" y="95" width="43" height="22" rx="5" fill="{["#38bdf8","#f59e0b","#a78bfa"][j%3]}"/><rect x="{49+j*65}" y="97" width="14" height="17" fill="#e0f2fe"/></g>')
  caption='Traffic signal · one observation is one vehicle’s delay'
 elif case=='order_picking':
  for z in range(5):
   x=130+z*140;items.append(f'<text x="{x+35}" y="25" text-anchor="middle" font-size="16">Zone {"ABCDE"[z]}</text>')
   for j in range(4):items.append(f'<rect x="{x}" y="{45+j*32}" width="70" height="25" fill="#cbd5e1" stroke="#64748b"/><path d="M{x+23} {45+j*32} V{70+j*32} M{x+47} {45+j*32} V{70+j*32}" stroke="#64748b"/>')
  x=165+(int(row.zone)-1)*140;path=f'M 60 205 L {x} 205 L {x} 85 L {x} 205 L 60 205'
  items.append(f'<path d="{path}" fill="none" stroke="#0d9488" stroke-dasharray="7 5"/><g><animateMotion path="{path}" dur="5s" repeatCount="indefinite"/><circle r="12" fill="#0d9488"/><rect x="-8" y="-7" width="16" height="14" fill="#fbbf24"/></g><text x="20" y="235" font-size="15">Order staging</text>')
  caption='Warehouse picking · storage zones and picker route'
 elif case=='checkout':
  for lane in range(6):
   y=22+lane*34;active=int(row.lane)==lane+1
   items.append(f'<text x="15" y="{y+14}" font-size="15">Lane {lane+1}</text><rect x="700" y="{y-2}" width="90" height="24" rx="4" fill="#0d9488"/><text x="745" y="{y+15}" text-anchor="middle" font-size="13" fill="white">Checkout</text>')
   for j in range(5):items.append(f'<circle class="customer" cx="{240+j*65}" cy="{y+10}" r="11" fill="{"#f43f5e" if active else "#94a3b8"}"/>')
  caption='Supermarket queues · each shopper contributes one wait'
 elif case in ['home_energy','commuting']:
  for j in range(12):
   p=pop.iloc[j*max(1,len(pop)//12)];x=55+(j%6)*140;y=40+(j//6)*100
   items.append(f'<rect x="{x}" y="{y+23}" width="65" height="45" fill="{_color(p.value,pop)}"/><path d="M{x-8} {y+24} L{x+32} {y} L{x+73} {y+24} Z" fill="#64748b"/><rect class="window" x="{x+12}" y="{y+35}" width="14" height="14" fill="#fef08a"/>')
  if case=='commuting':items.append('<path d="M50 225 H850" stroke="#64748b" stroke-width="18"/><g><animateMotion path="M50 225 H850" dur="5s" repeatCount="indefinite"/><rect x="-25" y="-18" width="50" height="22" rx="5" fill="#38bdf8"/><circle cx="-16" cy="6" r="6" fill="#0f172a"/><circle cx="16" cy="6" r="6" fill="#0f172a"/></g>')
  caption='Model town · one colored home represents one household' if case=='home_energy' else 'Travel to work · homes and a moving commuter route'
 elif case=='basketball_sampling':
  items=['<rect x="20" y="15" width="860" height="210" fill="#d6a568" stroke="white" stroke-width="3"/><path d="M450 15 V225" stroke="white" stroke-width="2"/><circle cx="450" cy="120" r="42" fill="none" stroke="white" stroke-width="2"/><rect x="745" y="75" width="125" height="90" fill="none" stroke="white" stroke-width="2"/><circle cx="850" cy="120" r="10" fill="none" stroke="#ef4444" stroke-width="4"/>']
  for j,(x,y) in enumerate([(610,65),(580,175),(700,180),(730,55),(650,120)]):items.append(f'<circle cx="{x}" cy="{y}" r="17" fill="#2563eb"/><text x="{x}" y="{y+6}" fill="white" font-size="14" text-anchor="middle">{j+1}</text>')
  items.append('<g><animateMotion path="M650 120 Q740 -5 850 120" dur="1.5s" repeatCount="indefinite"/><circle r="10" fill="#f59e0b" stroke="#78350f" stroke-width="2"/></g>')
  caption=f'Basketball · Player {int(row.player):02d}, game {int(row.game)}: {row.value:g} points'
 elif case=='soccer_sampling':
  items=['<rect x="20" y="15" width="860" height="210" fill="#15803d" stroke="white" stroke-width="3"/><path d="M450 15 V225" stroke="white" stroke-width="2"/><circle cx="450" cy="120" r="34" fill="none" stroke="white" stroke-width="2"/><rect x="20" y="65" width="105" height="110" fill="none" stroke="white" stroke-width="2"/><rect x="775" y="65" width="105" height="110" fill="none" stroke="white" stroke-width="2"/>']
  x=20+row.x/105*860;y=15+row.y/68*210;ex=20+row.end_x/105*860;ey=15+row.end_y/68*210
  path=f'M{x} {y} L{ex} {ey}'
  items.append(f'<path d="{path}" fill="none" stroke="#fde047" stroke-width="3" stroke-dasharray="8 5"/><circle cx="{x}" cy="{y}" r="12" fill="#2563eb"/><circle cx="{ex}" cy="{ey}" r="12" fill="#ef4444"/><g><animateMotion path="{path}" dur="2s" repeatCount="indefinite"/><circle r="7" fill="white" stroke="#0f172a" stroke-width="2"/></g>')
  caption=f'Soccer · selected pass travels {row.value:.1f} m between its recorded endpoints'
 else:
  items=['<rect x="190" y="15" width="520" height="210" fill="#0e7490" stroke="white" stroke-width="3"/><rect x="230" y="15" width="440" height="210" fill="none" stroke="white" stroke-width="2"/><path d="M190 120 H710 M230 65 H670 M230 175 H670 M450 65 V175" stroke="white" stroke-width="2"/><path d="M190 120 H710" stroke="#0f172a" stroke-width="5"/><circle cx="310" cy="210" r="12" fill="#2563eb"/><circle cx="580" cy="30" r="12" fill="#ef4444"/><g><animateMotion path="M310 205 Q500 85 575 55" dur="1.2s" repeatCount="indefinite"/><circle r="7" fill="#fde047"/></g>']
  caption=f'Tennis · Player {int(row.player):02d}, serve {int(row.serve)}: {row.value:.1f} km/h'
 status='Illustration of the population' if sample is None or sample.empty else f'Latest collected observation: {row.value:.2f} {meta["units"]}'
 return f'''<!doctype html><html><head><meta charset="utf-8"><style>body{{margin:0;background:#f1f5f9;color:#12263a;font:18px Arial,sans-serif}}.heading{{padding:12px 16px;font-weight:bold}}svg{{width:100%;max-height:245px;display:block}}.status{{padding:8px 16px;font-size:17px}}.car{{animation:drive 4s linear infinite}}.customer{{animation:queue 3s ease-in-out infinite alternate}}.window,.signal{{animation:glow 2s ease-in-out infinite alternate}}@keyframes drive{{to{{transform:translateX(400px)}}}}@keyframes queue{{to{{transform:translateX(32px)}}}}@keyframes glow{{to{{opacity:.45}}}}@media(prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style></head><body><div class="heading">{html.escape(caption)}</div><svg viewBox="0 0 900 245" role="img" aria-label="{html.escape(caption)}">{''.join(items)}</svg><div class="status">{html.escape(status)}</div></body></html>'''


def render_scene(pop,meta,sample=None):components.html(scene_html(pop,meta,sample),height=340,scrolling=False)


def population_plot(pop,meta,sample=None):
 sample=pop.iloc[:0] if sample is None else sample
 if meta['visual']=='soccer_sampling':
  fig=go.Figure(go.Scattergl(x=pop.x,y=pop.y,mode='markers',marker=dict(color=pop.value,colorscale='Viridis',size=7,colorbar=dict(title='metres')),customdata=pop[['unit_id','value']],hovertemplate='%{customdata[0]}<br>Pass: %{customdata[1]:.1f} m<extra></extra>',name='All passes'))
  fig.update_xaxes(range=[0,105]);fig.update_yaxes(range=[0,68])
 else:
  grid=pop.pivot(index='y',columns='x',values='value').sort_index()
  fig=go.Figure(go.Heatmap(x=grid.columns,y=grid.index,z=grid.values,colorscale='Viridis',colorbar=dict(title=meta['units']),hoverongaps=False,hovertemplate='Column %{x}<br>Row %{y}<br>Value %{z:.2f}<extra></extra>'))
  labels=pop[['y','y_label']].drop_duplicates().sort_values('y');step=max(1,int(np.ceil(len(labels)/12)))
  fig.update_yaxes(tickvals=labels.y.iloc[::step],ticktext=labels.y_label.iloc[::step],autorange='reversed')
 if len(sample):fig.add_trace(go.Scatter(x=sample.x,y=sample.y,mode='markers',marker=dict(symbol='circle-open',size=12,color='#f43f5e',line_width=2),customdata=sample[['unit_id','value']],hovertemplate='%{customdata[0]}<br>%{customdata[1]:.2f}<extra></extra>',name='Collected sample'))
 fig.update_xaxes(title=meta['x_title'],automargin=True);fig.update_yaxes(title=meta['y_title'],automargin=True)
 return fig
