"""Readable Data Collection classroom interface: samples, X-bar, and intervals."""
from __future__ import annotations
import hashlib,html,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sampling_engine import (METHODS,SRS,STRAT_PROP,STRAT_EQUAL,SYSTEMATIC,CLUSTER,TWO_STAGE,CONVENIENCE,
                             source_catalog,load_population,collect_sample,repeat_samples,group_variation)
from sampling_export import sampling_workbook,confidence_results
from engineering_sampling import ENGINEERING_CASES,generate_engineering_population
from engineering_visuals import render_scene as engineering_scene,engineering_population_plot,render_details
from community_sampling import COMMUNITY_CASES,generate_community_population
from community_visuals import render_scene as community_scene,population_plot as community_plot

CATEGORY_OPTIONS=['All scenarios','Engineering & construction','Traffic engineering','Everyday life','Sports','Historical data']
METHOD_LABELS={SRS:'Simple random',STRAT_PROP:'Stratified — proportional sample sizes',STRAT_EQUAL:'Stratified — equal sample sizes',
 SYSTEMATIC:'Systematic',CLUSTER:'Cluster — collect whole groups',TWO_STAGE:'Two-stage — groups, then individuals',CONVENIENCE:'Convenience'}
PROFILES={
 'housing':('One census block group','A survey frame of 1,867 census block groups in the Los Angeles area, using historical 1990 data. A block group contains several nearby homes. The recorded value is the median house value within that group, in thousands of 1990 dollars.',
 'The map is divided into 27 small geographic areas for group sampling. Four north-to-south bands are available for stratified sampling.','Dots are census block groups at their recorded locations. Similar colors indicate similar median housing values.'),
 'steel':('One 15-minute meter reading','Electricity readings from one steel plant during 28 recorded days. There are 2,688 observations; each measures energy used during a 15-minute interval.',
 'Operating-load groups are Light, Medium, and Maximum. For cluster sampling, one group is all readings from one day.','Rows are actual dates; columns are times of day. Each cell is one meter reading.'),
 'bikes':('One hour of bike-share activity','2,067 recorded hourly rental counts from the first 90 recorded dates of a bike-share dataset. The value is total rentals across the system during one hour.',
 'Time-of-day groups distinguish overnight, morning commute, midday, evening commute, and late evening. A day can also be selected as a whole group.','Rows are dates and columns are hours. Each cell shows rentals during that hour.'),
 'air':('One hourly pollution reading','580 available hourly nitrogen-dioxide readings from one roadside monitoring site during a 28-day period. Missing readings are excluded.',
 'Night, morning, afternoon, and evening form time-of-day groups. A whole monitoring day can be selected as a group.','Rows are dates; columns are hours. Blank cells have no usable reading and cannot be sampled.'),
 'oats':('One field subplot','72 oat-growing subplots in a recorded field experiment. There are six field blocks, with 12 subplots in each block. The outcome is the recorded yield from one subplot.',
 'Each block contains three oat varieties and four nitrogen levels. Nitrogen level can define strata, and field blocks can define clusters.','The grid groups subplots by block, variety, and nitrogen level. The treatment layout is schematic.'),
 'shafts':('One machined shaft','1,200 shafts produced in sequence and packed into 24 cartons of 50 shafts. The recorded value is the diameter of one shaft.',
 'A carton is a physical box of 50 consecutive shafts. One tool-use period contains 200 shafts made before the tool is replaced.','Each row is a carton. Columns 1–50 are shafts inside it; the row label gives the actual shaft numbers.'),
 'production_lines':('One manufactured part','1,380 parts from five production lines. Lines produce 480, 360, 240, 180, and 120 parts, with different average diameters and variability.',
 'A line can be used as a stratum. A production lot is a group of up to 30 consecutive parts from one line.','Rows are physical production lines. Each cell is a part, and shorter lines have fewer cells.'),
 'pallets':('One component','1,188 electrical components stored on 36 warehouse pallets. Each component has a measured resistance. Pallets contain between 24 and 42 components.',
 'A pallet is the first-stage group. Two-stage sampling selects pallets and then components inside them. Suppliers can also define strata.','The warehouse map shows the mean resistance within each pallet. The detail view shows the individual components.'),
 'asphalt':('One possible pavement core location','720 candidate core locations on a 1,200 m long, 7.2 m wide road. The outcome is hypothetical pavement thickness at one location.',
 'A paving sublot is a 200 m length across both lanes. There are six sublots. Smaller road sections are 100 m long; these are available for cluster sampling.','Distance along the road is horizontal; position across its width is vertical. White lines mark lanes and sublot boundaries.'),
 'concrete':('One concrete delivery load','80 concrete deliveries, each linked to a slab placement area. For strength, one observation is the average of three specimen results from the same load. Slump can be studied instead.',
 'Suppliers can define strata. A batch group contains four successive delivery loads. Three specimens from one load remain one sampled delivery.','Trucks are delivery loads. Each colored slab cell is the placement area associated with one load.')}

@st.cache_data(show_spinner=False)
def cached_population(case):return load_population(case)

@st.cache_data(max_entries=12,ttl=900,show_spinner=False)
def cached_engineering_population(case,settings):
 return generate_community_population(case,settings) if case in COMMUNITY_CASES else generate_engineering_population(case,settings)

@st.cache_data(max_entries=4,ttl=600,show_spinner=False)
def cached_workbook(pop,meta,config,sample=None,summary=None,repeated=None,draws=None,parameters=None):
 return sampling_workbook(pop,meta,config,sample,summary,repeated,draws,parameters)


def readable_style():
 st.markdown('''<style>
 .block-container{max-width:1580px;padding-top:1.8rem;font-family:Arial,Helvetica,sans-serif}
 [data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:19px;line-height:1.6}
 [data-testid="stWidgetLabel"] p{font-size:18px!important;font-weight:600}
 [data-testid="stCaptionContainer"] p{font-size:17px!important;line-height:1.55;color:#334155}
 button p,[role="tab"] p,input,[data-baseweb="select"]{font-size:18px!important}
 [data-testid="stMetricLabel"] p{font-size:18px!important;white-space:normal!important}
 [data-testid="stMetricValue"]{font-size:30px!important}
 .population-card{background:white;border:1px solid #cbd5e1;border-left:6px solid #0d9488;border-radius:12px;padding:22px 26px;margin:16px 0 24px}
 .population-card h3{margin:0 0 12px;font-size:25px;color:#123044}.population-card p{font-size:19px;line-height:1.65;margin:10px 0;color:#183247}
 .population-facts{display:flex;flex-wrap:wrap;gap:14px;margin-top:15px}.population-facts div{background:#edf5f8;padding:12px 16px;border-radius:8px;flex:1;min-width:180px;font-size:18px}
 </style>''',unsafe_allow_html=True)


def layout(fig,title='',height=440):
 fig.update_layout(title=None,height=height,margin=dict(l=40,r=30,t=35,b=65),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='white',
  font=dict(family='Arial, sans-serif',size=18,color='#12263a'),legend=dict(orientation='h',y=1.12,x=0,font=dict(size=16)))
 fig.update_xaxes(automargin=True,title_font=dict(size=18),tickfont=dict(size=16))
 fig.update_yaxes(automargin=True,title_font=dict(size=18),tickfont=dict(size=16))
 for trace in fig.data:
  if trace.type=='heatmap':trace.update(colorbar=dict(tickfont=dict(size=16),title=dict(font=dict(size=17))))
 return fig


def chart(fig,title,key,height=440,legend=False):
 st.markdown('**'+title+'**');fig=layout(fig,height=height);fig.update_layout(showlegend=legend)
 st.plotly_chart(fig,use_container_width=True,key=key)


def category(case,meta):
 if case in COMMUNITY_CASES:return meta['category']
 return 'Engineering & construction' if case in ENGINEERING_CASES else 'Historical data'


def description(case,meta,pop):
 if case in PROFILES:unit,plain,groups,view=PROFILES[case]
 else:unit,plain,groups,view=(meta['unit_name'],meta['plain_population'],meta['group_explanation'],meta['collection_explanation'])
 title=meta['title'].replace(' (generated)','')
 kind='Generated classroom population' if meta.get('data_kind')=='generated' else 'Historical recorded population'
 content=f'<div class="population-card"><h3>{html.escape(title)}</h3><p>{html.escape(plain)}</p><p><b>How the population is grouped:</b> {html.escape(groups)}</p><p><b>How to read the map:</b> {html.escape(view)}</p><div class="population-facts"><div><b>Population size</b><br>{len(pop):,} observations</div><div><b>One observation</b><br>{html.escape(unit)}</div><div><b>Recorded value</b><br>{html.escape(meta["variable"])} ({html.escape(meta["units"])})</div></div><p style="font-size:17px;margin-top:16px">{kind}</p></div>'
 st.markdown(content,unsafe_allow_html=True)
 return view


def engineering_settings(case):
 with st.expander('Change the generated population',expanded=False):
  a,b,c=st.columns(3)
  with a:seed=st.number_input('Population generation seed',0,2**32-1,2026,key='engineering_seed_'+case)
  with b:between=st.slider('Group / spatial differences',0.,2.,1.,.1,key='engineering_between_'+case)
  with c:noise=st.slider('Within-group noise multiplier',.25,2.,1.,.05,key='engineering_noise_'+case)
  settings=dict(seed=int(seed),between_scale=float(between),noise_scale=float(noise))
  if case=='shafts':settings['periodic']=st.checkbox('Add a period-20 machining problem',False,key='engineering_periodic')
  if case=='asphalt':settings['thin_patch']=st.checkbox('Include a localized thin patch',True,key='engineering_thin_patch')
  if case=='concrete':settings['concrete_measure']=st.selectbox('Concrete outcome',['Strength','Slump'],key='engineering_concrete_measure')
  st.write('The population seed creates the outcomes. The sampling seed chooses which observations to collect.')
 return settings


def population_plot(pop,meta,sample=None):
 selected=pop.iloc[:0] if sample is None else sample
 case=meta.get('model_parameters',{}).get('case')
 if case in COMMUNITY_CASES:return community_plot(pop,meta,selected)
 if case in ENGINEERING_CASES:return engineering_population_plot(pop,meta,selected)
 if meta['visual']=='map':
  fig=go.Figure(go.Scattergl(x=pop.x,y=pop.y,mode='markers',marker=dict(color=pop.value,colorscale='Viridis',size=8,colorbar=dict(title=meta['units'])),customdata=pop[['unit_id','value']],hovertemplate='%{customdata[0]}<br>%{customdata[1]:.2f}<extra></extra>',name='Population'))
 else:
  grid=pop.pivot(index='y',columns='x',values='value').sort_index()
  fig=go.Figure(go.Heatmap(x=grid.columns,y=grid.index,z=grid.values,colorscale='Viridis',colorbar=dict(title=meta['units']),hoverongaps=False))
  ys=pop[['y','y_label']].drop_duplicates().sort_values('y');skip=max(1,int(np.ceil(len(ys)/12)))
  fig.update_yaxes(tickvals=ys.y.iloc[::skip],ticktext=ys.y_label.iloc[::skip],autorange='reversed')
  xs=pop[['x','x_label']].drop_duplicates().sort_values('x');skip=max(1,int(np.ceil(len(xs)/12)))
  fig.update_xaxes(tickvals=xs.x.iloc[::skip],ticktext=xs.x_label.iloc[::skip],tickangle=-35 if meta['visual']=='field' else 0)
 if len(selected):fig.add_trace(go.Scattergl(x=selected.x,y=selected.y,mode='markers',marker=dict(symbol='circle-open',size=13,color='#f43f5e',line_width=2),text=selected.unit_id,name='Collected observations'))
 fig.update_xaxes(title=meta['x_title']);fig.update_yaxes(title=meta['y_title'])
 return fig


def ci_columns(frame):
 result=frame.copy();working=~result.design_inference_available.astype(bool)
 for target,source in [('ci_lower','lower'),('ci_upper','upper')]:
  result[target]=np.where(working,result['working_'+source],result[source])
 result['mean_estimate']=np.where(working,result.sample_mean,result.estimate)
 return result


def single_summary(run):
 r=ci_columns(pd.DataFrame([run['summary']])).iloc[0]
 a,b,c=st.columns(3);a.metric('Observations collected',int(r.n));b.metric('Estimated mean',f'{r.mean_estimate:.3f}');c.metric('Population mean',f'{r.true_mean:.3f}')
 st.markdown(f'**{r.confidence:.0%} confidence interval for the mean:** {r.ci_lower:.3f} to {r.ci_upper:.3f} {run["meta"]["units"]}')
 if not r.design_inference_available:st.caption('This interval uses a simple-random-sample approximation. Ordering or limited access can make it less reliable.')
 if run['config']['method'] in [STRAT_PROP,STRAT_EQUAL,CLUSTER,TWO_STAGE]:st.caption('The estimate accounts for how the groups were sampled and their sizes in the population.')
 if run['config']['method']==SYSTEMATIC:
  st.write(f'Random start: **observation {int(r.random_start)}**. Then collect every **{int(run["config"]["step"])}-th** observation.')
 with st.expander('Collected data and downloads'):
  st.dataframe(run['sample'],hide_index=True,use_container_width=True)
  st.download_button('Download collected sample · CSV',run['sample'].to_csv(index=False).encode(),'sampling_sample.csv','text/csv',key='sampling_single_csv')
  if st.checkbox('Prepare sample Excel workbook',False,key='sampling_prepare_single_excel'):
   data=cached_workbook(run['pop'],run['meta'],run['config'],sample=run['sample'],summary=run['summary'],parameters=run['parameters'])
   st.download_button('Download sample and population · Excel',data,'sampling_sample.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='sampling_single_xlsx')


@st.fragment(run_every=.5)
def population_workbench(pop,meta,case,signature):
 run=st.session_state.get('sampling_single')
 if run is not None and run['signature']!=signature:run=None
 selected=None
 if run is not None:
  cols=st.columns(5)
  if cols[0].button('▶ Animate collection',key='sampling_play'):run['playing']=True
  if cols[1].button('⏸ Pause collection',key='sampling_pause'):run['playing']=False
  if cols[2].button('One selected unit',key='sampling_step'):run['shown']=min(len(run['sample']),run['shown']+1);run['playing']=False
  if cols[3].button('Reveal whole sample',key='sampling_finish'):run['shown']=len(run['sample']);run['playing']=False
  if cols[4].button('Replay collection',key='sampling_replay'):run['shown']=0;run['playing']=False
  speed=st.select_slider('Collection speed',[1,2,5,10,25,50,100],value=5,key='sampling_speed')
  if run['playing']:run['shown']=min(len(run['sample']),run['shown']+speed)
  if run['shown']==len(run['sample']):run['playing']=False
  selected=run['sample'].iloc[:run['shown']]
  st.progress(run['shown']/len(run['sample']),text=f'{run["shown"]} of {len(run["sample"])} observations collected')
 if case in COMMUNITY_CASES:community_scene(pop,meta,selected)
 elif case in ENGINEERING_CASES:engineering_scene(pop,meta,selected)
 chart(population_plot(pop,meta,selected),'The population and your sample','sampling_population_plot',height=510)
 st.caption('Color shows the recorded value. Pink outlines identify collected observations.')
 if case in ENGINEERING_CASES:render_details(pop,meta,selected)
 if run is not None:
  if run['shown']==len(run['sample']):single_summary(run)
  else:st.caption('Complete collection to calculate the sample mean and confidence interval.')


def repeated_view(pop,meta,signature):
 run=st.session_state.get('sampling_repeated')
 if run is None or run['signature']!=signature:
  st.info('Choose the number of samples and click Run repeated sampling studies to compare sample means and confidence intervals.')
  return
 all_results=ci_columns(run['results'])
 shown=st.slider('Completed samples to inspect',1,len(all_results),len(all_results),key='sampling_repeat_reveal') if len(all_results)>1 else 1
 visible=all_results.iloc[:shown];truth=float(pop.value.mean());a,b,c=st.columns(3)
 a.metric('Samples shown',len(visible));b.metric('Average of the sample estimates',f'{visible.mean_estimate.mean():.3f}');c.metric('SD of the sample estimates',f'{visible.mean_estimate.std(ddof=0):.3f}')
 curve=st.checkbox('Show a normal curve for comparison',False,key='sampling_normal_curve')
 left,right=st.columns(2)
 with left:
  fig=go.Figure(go.Histogram(x=pop.value,histnorm='probability density',marker_color='#0d9488',opacity=.8))
  fig.add_vline(x=truth,line_dash='dash');fig.update_xaxes(title='Individual value ('+meta['units']+')');fig.update_yaxes(title='Density')
  chart(fig,'Population values, X','sampling_population_hist')
 with right:
  values=visible.mean_estimate;fig=go.Figure(go.Histogram(x=values,histnorm='probability density',marker_color='#3b82f6',opacity=.8))
  if curve and len(values)>2 and values.std(ddof=0)>0:
   xx=np.linspace(values.mean()-4*values.std(ddof=0),values.mean()+4*values.std(ddof=0),250)
   fig.add_trace(go.Scatter(x=xx,y=stats.norm.pdf(xx,values.mean(),values.std(ddof=0)),line_color='#ef4444'))
  fig.add_vline(x=truth,line_dash='dash');fig.update_xaxes(title='Sample estimate ('+meta['units']+')');fig.update_yaxes(title='Density')
  chart(fig,'Means from repeated samples, X̄','sampling_means_hist')
 st.write('Each value on the right comes from one complete sample. Increasing sample size changes the distribution of means; increasing the number of repeated samples makes that distribution easier to see.')
 fig=go.Figure();tail=visible.tail(100)
 for contains,color in [(True,'#0d9488'),(False,'#e05252')]:
  h=tail[(tail.ci_lower<=truth)&(tail.ci_upper>=truth)] if contains else tail[~((tail.ci_lower<=truth)&(tail.ci_upper>=truth))]
  xx=[];yy=[]
  for row in h.itertuples():xx.extend([row.ci_lower,row.ci_upper,None]);yy.extend([row.replicate,row.replicate,None])
  fig.add_trace(go.Scatter(x=xx,y=yy,mode='lines',line=dict(color=color,width=2),name='Includes population mean' if contains else 'Does not include population mean'))
 fig.add_vline(x=truth,line_dash='dash',line_color='#12263a');fig.update_xaxes(title='Confidence interval ('+meta['units']+')');fig.update_yaxes(title='Sample number')
 chart(fig,'Confidence intervals from the repeated samples','sampling_cis',height=530,legend=True)
 st.caption('The dashed line is the known population mean. The latest 100 intervals are displayed; downloads include every sample shown above.')
 if not bool(visible.design_inference_available.iloc[0]):st.caption('Intervals use a simple-random-sample approximation for this method. A systematic pattern or incomplete population access can affect their reliability.')
 with st.expander('Inspect one of these samples'):
  inspector=st.slider('Inspect a repeated sample',1,shown,shown,key='sampling_inspector') if shown>1 else 1
  selected=run['draws'][run['draws'].replicate==inspector];part=pop[pop.unit_id.isin(selected.unit_id)]
  chart(population_plot(pop,meta,part),f'Observations in sample {inspector}','sampling_replicate_map',height=480)
  st.dataframe(selected,hide_index=True,use_container_width=True)
 with st.expander('Repeated-sample data and downloads'):
  clean=confidence_results(visible)
  st.dataframe(clean.tail(1000),hide_index=True,use_container_width=True)
  if st.checkbox('Prepare repeated-study Excel workbook',False,key='sampling_prepare_repeated_excel'):
   data=cached_workbook(pop,meta,run['config'],repeated=visible,draws=run['draws'][run['draws'].replicate<=shown],parameters=run['parameters'])
   st.download_button('Download repeated samples and intervals · Excel',data,'sampling_repeated_studies.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='sampling_repeated_xlsx')
  st.download_button('Download repeated-sample summary · CSV',clean.to_csv(index=False).encode(),'sampling_repeated_summary.csv','text/csv',key='sampling_repeat_csv')


def render_sampling_lab():
 readable_style();st.title('Data Collection')
 st.write('Explore a population, select observations, and compare means and confidence intervals from repeated samples.')
 catalog=source_catalog();a,b=st.columns([1,2])
 with a:collection=st.selectbox('Category',CATEGORY_OPTIONS,key='sampling_collection')
 keys=[k for k,v in catalog.items() if collection=='All scenarios' or category(k,v)==collection]
 with b:case=st.selectbox('Sampling scenario',keys,format_func=lambda k:catalog[k]['title'].replace(' (generated)',''),key='sampling_case')
 if case in ENGINEERING_CASES+COMMUNITY_CASES:pop,meta=cached_engineering_population(case,engineering_settings(case))
 else:pop,meta=cached_population(case)
 description(case,meta,pop);N=len(pop);M=pop.cluster.nunique()
 st.subheader('Choose how to collect the sample')
 with st.container(border=True):
  a,b=st.columns(2)
  with a:method=st.selectbox('Sampling method',METHODS,index=METHODS.index(meta.get('default_method',SRS)),format_func=lambda x:METHOD_LABELS[x],key='sampling_method_'+case)
  config={'method':method}
  with b:
   if method==SYSTEMATIC:
    config['step']=st.number_input('Collect every k-th observation',1,N//2,max(1,int(round(N/30))),key='sampling_step_size_'+case)
    st.caption(f'The first observation is chosen randomly from 1–{config["step"]}. Then the same interval is used throughout the population.')
   elif method in [CLUSTER,TWO_STAGE]:
    config['clusters']=st.number_input('Number of groups to select',2,M,min(4,M),key='sampling_m_'+case)
    if method==TWO_STAGE:config['per_cluster']=st.number_input('Observations per selected group',2,int(pop.groupby('cluster').size().max()),min(5,int(pop.groupby('cluster').size().max())),key='sampling_within_'+case)
    st.caption('Group means '+meta['cluster_label'].lower()+'. Whole-group sampling collects every observation in selected groups.')
   else:
    minimum=int(np.minimum(pop.groupby('stratum').size(),2).sum()) if method in [STRAT_PROP,STRAT_EQUAL] else 2
    config['n']=st.number_input('Sample size',minimum,N,min(max(30,minimum),N),key='sampling_n_'+case+'_'+method)
  a,b=st.columns(2)
  with a:level=st.select_slider('Confidence level',[.80,.90,.95,.99],value=.95,key='sampling_confidence')
  with b:
   with st.expander('Sampling seed'):
    seed=st.number_input('Sampling random seed',0,2**32-1,42,key='sampling_seed')
  if method in [STRAT_PROP,STRAT_EQUAL]:st.caption('Strata are '+meta['stratum_label'].lower()+'. Observations are selected randomly within every stratum.')
  signature=hashlib.sha256(json.dumps([case,meta['csv_sha256'],config,level],sort_keys=True).encode()).hexdigest()
  parameters=dict(confidence=level,seed=int(seed),created_utc=datetime.now(timezone.utc).isoformat())
  if meta.get('data_kind')=='generated':parameters['population_generation']=meta['model_parameters']
 collect,repeat=st.tabs(['Collect a sample','Repeated samples & confidence intervals'])
 with collect:
  if st.button('Collect one sample',type='primary',key='sampling_collect'):
   try:
    sample,summary=collect_sample(pop,config,int(seed),confidence=level)
    st.session_state.sampling_single=dict(signature=signature,case=case,config=config.copy(),sample=sample,summary=summary,parameters=parameters,pop=pop,meta=meta,shown=0,playing=False)
   except ValueError as exc:st.error(str(exc))
  population_workbench(pop,meta,case,signature)
 with repeat:
  st.write('Draw independent samples from the same population. Calculate one mean and one confidence interval from each sample.')
  a,b=st.columns([1,2])
  with a:R=st.number_input('Number of independent samples R',1,3000,300,key='sampling_R')
  with b:st.write('Use the sample size and method chosen above. Repeated samples may contain some of the same observations.')
  if st.button('Run repeated sampling studies',type='primary',key='sampling_repeat'):
   try:
    with st.spinner('Collecting repeated samples…'):results,draws=repeat_samples(pop,config,int(R),int(seed),confidence=level)
    st.session_state.sampling_repeated=dict(signature=signature,case=case,config=config.copy(),results=results,draws=draws,parameters={**parameters,'repetitions':int(R)})
   except ValueError as exc:st.error(str(exc))
  repeated_view(pop,meta,signature)
 with st.expander('Explore differences between groups'):
  by=st.radio('Compare groups by',['stratum','cluster'],format_func=lambda x:meta['stratum_label'] if x=='stratum' else meta['cluster_label'],horizontal=True,key='sampling_group_by')
  groups,_=group_variation(pop,by);fig=px.bar(groups.head(30),x=by,y='mean',error_y='std',color_discrete_sequence=['#0d9488'])
  fig.update_yaxes(title=meta['variable']);chart(fig,'Group means and within-group variation','sampling_groups',height=390)
  st.caption('Bars show group means; error bars show one within-group standard deviation.')
  st.dataframe(groups,hide_index=True,use_container_width=True)
 with st.expander('About the data and full population download'):
  st.write(meta['source']);st.write(meta['preprocessing'])
  if meta.get('model_parameters'):st.json(meta['model_parameters'],expanded=False)
  st.dataframe(pop.head(100),hide_index=True,use_container_width=True)
  if st.checkbox('Prepare full population Excel workbook',False,key='sampling_prepare_population'):
   data=cached_workbook(pop,meta,config,parameters=parameters)
   st.download_button('Download population · Excel',data,'sampling_population.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='sampling_population_xlsx')
