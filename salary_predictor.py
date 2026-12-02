import config
def predict_salary(category,years):
 lo,hi=config.SALARY_BANDS.get(category,(3,10));factor=min(1,max(0,years/8));return {'min_lakh':lo+(hi-lo)*.08*factor,'max_lakh':hi+(hi-lo)*.05*factor}
