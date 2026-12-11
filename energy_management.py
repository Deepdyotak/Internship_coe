def recommend(soc,soh,temp,drop=None):
    health='Healthy' if soh>=90 else 'Degradation detected' if soh>=80 else 'Attention required'
    alerts=[]
    if soh<80: alerts.append('Arrange battery inspection')
    if drop is not None and drop>10: alerts.append('Rapid degradation: inspect battery')
    if temp>=45: mode='Pause charging and reduce load'; alerts.append('High temperature')
    elif temp<5: mode='Avoid charging until temperature is suitable'
    elif soc>=90: mode='Stop charging; normal discharge if safe'
    elif soc<=20: mode='Recharge soon; reduce nonessential load'
    elif soh<80: mode='Gentle charging and reduced load'
    else: mode='Normal operation; prefer moderate charging'
    return health,mode,alerts
