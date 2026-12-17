from operator import index
import gradio as gr
import spaces
import math
import csv
from datetime import datetime
import pandas as pd

@spaces.GPU
def continuity1(proj_no, line_no, q, v):
    # Importing settings
    df_settings = pd.read_csv("settings.csv")
    df_settings = df_settings.dropna(how="all")
    v_max = float(df_settings.loc[df_settings["Spec"] == "v_max", "Val"].iloc[0])
    v_min = float(df_settings.loc[df_settings["Spec"] == "v_min", "Val"].iloc[0])
    # Warnings
    Warn = "\nWarning:\n"
    if v > v_max:
        Warn = Warn + "High velocity can cause erosion."
    elif v < v_min:
        Warn = Warn + "Low velocity can cause deposition of solids."
    else:
        Warn = ""
    # Industrial units -> SI units
    q1 = q / 3600 # m3/hr to m3/s
    # Calculation
    a = q1 / v # Cross-Section Area in m2
    r_sqr = a / math.pi # Square of radius in m2
    r = math.sqrt(r_sqr) # Radius in m
    # SI units -> Industrial units
    d1 = round(2 * r * 1000, 2) # m to mm
    d2 = round(d1 / 25.4, 2) # mm to inch
    # Logs
    logs = pd.read_csv("logs.csv")
    new_row = pd.DataFrame([{'Datetime':datetime.now(),'Proj':proj_no,'Line':line_no,'Q (m3/h)':q,'V (m/s)':v,'ID (mm)':d1,'Warn':Warn}])
    logs = pd.concat([logs,new_row],ignore_index=True)
    logs.to_csv("logs.csv", index=False)
    # Conclusion
    return "ID = {} mm ({} inch)".format(d1, d2) + Warn

with gr.Blocks() as Diameter:
    gr.Markdown("ID from Q and V")
    with gr.Row():
        proj_no = gr.Textbox(label="Project Number", value="")
        line_no = gr.Textbox(label="Line Serial Number", value="")
        q=gr.Number(label="Volumetric flow rate (m3/hr)",minimum=0)
        v=gr.Number(label="Velocity (m/s)",minimum=0, maximum=50,value=1.8)
    output = gr.Textbox(label="Result: Internal Diameter (mm)")
    calc_btn1 = gr.Button("Run")
    calc_btn1.click(
        fn=continuity1,
        inputs=[proj_no,line_no,q,v],
        outputs = output
    )
    gr.Markdown("# Blog")
    gr.Markdown("Main Equation: Conservation of Mass (Q=A*v)")

@spaces.GPU
def frictionFactor(rpr,re):
    t1 = rpr / 3.7
    t2 = 5.74 / math.pow(re, 0.9)
    t3 = t1 + t2
    t4 = math.pow(math.log10(t3), 2)
    f = 0.25 / t4
    return f

pipeRoughness = pd.read_csv("pipeRoughness.csv")

@spaces.GPU
def minorLoss(n_gl, d_gl, n_ga, d_ga, n_elb, d_elb, n_ret, d_ret):
    # write code here
    l_gl = n_gl * 400 * d_gl # globe valve
    l_ga = n_ga * 10 * d_ga # gate valve
    l_elb = n_elb * 30 * d_elb # elbow
    l_ret = n_ret * 50 * d_ret # return bend
    eqL = (l_ret + l_elb + l_gl + l_ga) / 1000 # mm to m
    return eqL

with gr.Blocks() as MinorLoss:
    with gr.Row():
        n_gl = gr.Number(label="Number of globe valves",minimum=0)
        d_gl = gr.Number(label="ID of globe valves (mm)",minimum=0)
        n_ga = gr.Number(label="Number of gate valves",minimum=0)
        d_ga = gr.Number(label="ID of gate valves (mm)",minimum=0)
    with gr.Row():
        n_elb = gr.Number(label="Number of elbows",minimum=0)
        d_elb = gr.Number(label="ID of elbows (mm)",minimum=0)
        n_ret = gr.Number(label="Number of return bends",minimum=0)
        d_ret = gr.Number(label="ID of return bends (mm)",minimum=0)
    output = gr.Number(label="Equivalent Length (m) i.e. minor loss")
    calc_btn1 = gr.Button("Run")
    calc_btn1.click(
        fn=minorLoss,
        inputs=[n_gl, d_gl, n_ga, d_ga, n_elb, d_elb, n_ret, d_ret],
        outputs = output
    )

@spaces.GPU
def totalLoss(proj_no, line_no, q, d, rho , mu, moc, l, eqL, pipe_loc, liq_state):
    # Importing settings
    df_settings = pd.read_csv("settings.csv")
    df_settings = df_settings.dropna(how="all")
    v_max = float(df_settings.loc[df_settings["Spec"] == "v_max", "Val"].iloc[0])
    v_min = float(df_settings.loc[df_settings["Spec"] == "v_min", "Val"].iloc[0])
    disPr = float(df_settings.loc[df_settings["Spec"] == "disPr", "Val"].iloc[0])
    sucPr = float(df_settings.loc[df_settings["Spec"] == "sucPr", "Val"].iloc[0])
    sucPrNBL = float(df_settings.loc[df_settings["Spec"] == "sucPrNBL", "Val"].iloc[0])
    # Industrial units -> SI units
    q1 = q / 3600 # m3/hr to m3/s
    d1 = d / 1000 # mm to m
    mu1 = mu / 1000 # cP (mPa*s) to Pa*S
    # Calculation
    a = 0.25 * math.pi * d1 * d1 # Cross-Section Area in m2
    v = q1 / a # Velocity in m/s
    # Warnings
    Warn = "\nWarnings:\n"
    if v > v_max:
        Warn = Warn + "High velocity can cause erosion.\n"
    elif v < v_min:
        Warn = Warn + "Low velocity can cause deposition of solids.\n"
    re = rho * v * d1 / mu1 # Reynolds number
    pr = float(pipeRoughness.loc[pipeRoughness["moc"] == moc, "pr"].iloc[0])
    rpr = pr / d
    if re > 4000:
        f = frictionFactor(rpr,re) # Turbulent
    elif re < 2100:
        f = 64 / re # Laminar
    else:
        f = max(64/re, frictionFactor(rpr,re)) # Transient
        Warn = Warn + "Assumed friction factor: MAX(Laminar, Turbulent) | Actual flow regime: Transient\n"
    l = l + eqL # major loss + minor loss
    h = round((f*(l/d1)*math.pow(v,2))/(2*9.81), 2) # m
    # SI units -> Industrial units
    delP = (rho * 9.81 * h) # m to Pa
    delP = round(delP / math.pow(10, 5), 2) # Pa to Bar
    if pipe_loc == "Discharge":
        p_bar_std = disPr * (l / 100)
    elif pipe_loc == "Suction":
        if liq_state == "Sub-Cooled":
            p_bar_std = sucPr * (l / 100)
        elif liq_state == "Boiling":
            p_bar_std = sucPrNBL * (l / 100)
    if delP > p_bar_std:
        Warn = Warn + "Friction loss is high. Consider using a larger pipe."
    # Warnings
    if Warn == "\nWarnings:\n":
        Warn = ""
    # Logs
    logs = pd.read_csv("logs.csv")
    new_row = pd.DataFrame([{
        'Datetime':datetime.now(),
        'Proj':proj_no,
        'Line':line_no,
        'Q (m3/h)':q,
        'V (m/s)':v,
        'ID (mm)':d,
        'd (kg/m3)':rho,
        'v (cP)':mu,
        'L (m)':l,
        'Eq. L (m)':eqL,
        'Loc':pipe_loc,
        'state':liq_state,
        '△P (Bar)':delP,
        'Warn':Warn
        }])
    logs = pd.concat([logs,new_row],ignore_index=True)
    logs.to_csv("logs.csv", index=False)
    # Conclusion
    return "Total Friction Loss = {} m ({} Bar)".format(h, delP) + Warn

with gr.Blocks() as TotalLoss:
    with gr.Row():
        proj_no = gr.Textbox(label="Project Number", value="")
        line_no = gr.Textbox(label="Line Serial Number", value="")
        q = gr.Number(label="Volumetric flow rate (m3/hr)",minimum=0)
        d = gr.Number(label="Internal Diameter (mm)",minimum=0)
    with gr.Row():
        rho = gr.Number(label="Density (kg/mr)", minimum=0, value=1000)
        mu = gr.Number(label="Viscosity", minimum=0)
        moc = gr.Dropdown(pipeRoughness["moc"].tolist(), label="MOC")
        l = gr.Number(label="Total pipeline length (m)",minimum=0)
    with gr.Row():
        eqL = gr.Number(label="Equivalent length (minor loss)", minimum=0)
        pipe_loc = gr.Dropdown(["Discharge", "Suction"], label="Pipe Location")
        liq_state = gr.Dropdown(["Sub-Cooled", "Boiling"], label="Liquid State (only for suction)")
    with gr.Row():
        output = gr.Textbox(label="Result: total pressure drop due to friction")
        calc_btn1 = gr.Button("Run")
        calc_btn1.click(
            fn=totalLoss,
            inputs=[proj_no, line_no, q, d, rho , mu, moc, l, eqL, pipe_loc, liq_state],
            outputs = output
        )
    gr.Markdown("# Blog")
    gr.Markdown("Main Equation: Conservation of Mass (Q=A*v), Darcy's equation, Swamee-Jain equation")
    gr.Markdown("When minor loss equals zero, total loss equals major loss.")
    gr.Markdown("When total pipeline length equals zero, total loss equals minor loss.")

@spaces.GPU
def npsha(pa,h,spgr,pf,psat,project_no,line_sr_no):
    ph = ((1000*spgr)*9.81*h)/100000
    if pa+ph-pf-psat <= 0:
        raise gr.Error("NPSHa should be more than 0!",duration=5)
    logs_npsha = pd.read_csv("logs_npsha.csv")
    new_row = pd.DataFrame([{
        'Datetime':datetime.now(),
        'pa':pa,'h':h,'spgr':spgr,'pf':pf,'psat':psat,
        'npsha':round(((pa+ph-pf-psat)*100000)/(1000*spgr*9.81),2),
        'Proj':project_no,
        'Pump':line_sr_no
    }])
    logs_npsha = pd.concat([logs_npsha,new_row],ignore_index=True)
    logs_npsha.to_csv("logs_npsha.csv", index=False)
    return "NPSH Available: {} m @ SPGR: {}".format(round(((pa+ph-pf-psat)*100000)/(1000*spgr*9.81),2),spgr)

with gr.Blocks() as NPSHa:
    with gr.Row():
        project_no = gr.Textbox(label="Project Number")
        line_sr_no = gr.Textbox(label="Pump Number")
    with gr.Row():
        pa = gr.Number(label="Absolute pressure on the surface of the liquid (Bar)", minimum=0, value=1.01325)
        h = gr.Number(label="Elevation (m)", value=0)
        spgr = gr.Number(label="Specific Gravity", minimum=0, value=1)
        pf = gr.Number(label="Frictional loss (Bar)", minimum=0)
        psat = gr.Number(label="Saturation pressure (Bar)", minimum=0, value=0.1)
    output = gr.Textbox(label="Result: NPSHa")
    calc_btn1 = gr.Button("Run")
    calc_btn1.click(
        fn=npsha,
        inputs=[pa,h,spgr,pf,psat,project_no,line_sr_no],
        outputs=output
    )
    gr.Markdown("# Blog")
    gr.Markdown("Equation for NPSHa: pa+ph-pf-psat, where ph=rho*g*h")

"""
    Affinity Laws
"""

@spaces.GPU
def scaleFlowByDia(q1,q2,d1,h1,m1):
    if q1 == 0:
        raise gr.Error("Old flow cannot be 0!")
    if q2 == 0:
        raise gr.Info("New flow shouldn't be 0!")
    if d1 == 0:
        raise gr.Warning("Old impeller diameter shouldn't be 0!")
    if h1 == 0:
        raise gr.Warning("Old head shouldn't be 0!")
    if m1 == 0:
        raise gr.Warning("Old power requirement shouldn't be 0!")
    d2 = round(d1*math.pow(q2/q1,1),2)
    h2 = round(h1*math.pow(q2/q1,2),2)
    m2 = round(m1*math.pow(q2/q1,3),2)
    return """
    revised diameter: {}
    revised head: {}
    revised power requirement (hydraulic): {}
    Note: speed (e.g. in RPM) is assumed to be constant.
    """.format(d2,h2,m2)

with gr.Blocks() as ScaleFlowByDiameter:
    gr.Markdown("Scaling flow by changing impeller diameter and possibly motor")
    with gr.Row():
        q1 = gr.Number(label="Old flow", minimum=0)
        q2 = gr.Number(label="New flow", minimum=0)
        d1 = gr.Number(label="Old diameter", minimum=0)
        h1 = gr.Number(label="Old head", minimum=0)
        m1 = gr.Number(label="Old power requirement (hydraulic)", minimum=0)
    with gr.Row():
        output = gr.Textbox(label="Scaling by changing impeller diameter")
        calc_btn1 = gr.Button("Run")
        calc_btn1.click(
            fn=scaleFlowByDia,
            inputs=[q1,q2,d1,h1,m1],
            outputs=output
        )

@spaces.GPU
def scaleFlowByN(q1,q2,n1,h1,m1):
    if q1 == 0:
        raise gr.Error("Old flow cannot be 0!")
    if q2 == 0:
        raise gr.Info("New flow shouldn't be 0!")
    if n1 == 0:
        raise gr.Warning("Old speed shouldn't be 0!")
    if h1 == 0:
        raise gr.Warning("Old head shouldn't be 0!")
    if m1 == 0:
        raise gr.Warning("Old power requirement shouldn't be 0!")
    n2 = round(n1*math.pow(q2/q1,1),2)
    h2 = round(h1*math.pow(q2/q1,2),2)
    m2 = round(m1*math.pow(q2/q1,3),2)
    return """
    revised speed: {}
    revised head: {}
    revised power requirement (hydraulic): {}
    Note: impeller diameter is assumed to be constant.
    """.format(n2,h2,m2)

with gr.Blocks() as ScaleFlowBySpeed:
    gr.Markdown("Scaling flow by changing speed and possibly motor")
    with gr.Row():
        q1 = gr.Number(label="Old flow", minimum=0)
        q2 = gr.Number(label="New flow", minimum=0)
        n1 = gr.Number(label="Old speed", minimum=0)
        h1 = gr.Number(label="Old head", minimum=0)
        m1 = gr.Number(label="Old power requirement (hydraulic)", minimum=0)
    with gr.Row():
        output = gr.Textbox(label="Scaling by changing speed")
        calc_btn1 = gr.Button("Run")
        calc_btn1.click(
            fn=scaleFlowByN,
            inputs=[q1,q2,n1,h1,m1],
            outputs=output
        )
    gr.Markdown("# Blog")
    gr.Markdown("Equations for scaling pumps: Affinity laws")

with gr.Blocks() as ScalingPumps:
    ScaleFlowByDiameter.render()
    ScaleFlowBySpeed.render()

"""
    Additional features
"""

@spaces.GPU
def limits():
    lim = pd.read_csv("settings.csv")
    lim = lim.dropna(how="all")
    return lim

with gr.Blocks() as Limits:
    output = gr.DataFrame(interactive=False)
    calc_btn1 = gr.Button("Refresh")
    calc_btn1.click(
        fn=limits,
        inputs=[],
        outputs=output
    )

@spaces.GPU
def history():
    hist = pd.read_csv("logs.csv")
    hist = hist.dropna(how="all")
    return hist

def logs_npsha():
    logs_npsha = pd.read_csv("logs_npsha.csv")
    logs_npsha = logs_npsha.dropna(how="all")
    return logs_npsha

with gr.Blocks() as History:
    output1 = gr.DataFrame(interactive=False)
    calc_btn1 = gr.Button("Refresh (Piping)")
    calc_btn1.click(
        fn=history,
        inputs=[],
        outputs=output1
    )
    output2 = gr.DataFrame(interactive=False)
    calc_btn2 = gr.Button("Refresh (NPSHa)")
    calc_btn2.click(
        fn=logs_npsha,
        inputs=[],
        outputs=output2
    )

@spaces.GPU
def updateLimits(v_min,v_max,disPr,sucPr,sucPrNBL):
    if v_max is None or v_min is None or disPr is None or sucPr is None or sucPrNBL is None:
        raise gr.Error("Enter non-null values.",duration=5)
    if v_max<=v_min:
        raise gr.Error("Maximum Velocity should be higher than Minimum Velocity.",duration=5)
    df = pd.read_csv("settings.csv")
    df.loc[df["Spec"]=="v_min","Val"] = v_min
    df.loc[df["Spec"]=="v_max","Val"] = v_max
    df.loc[df["Spec"] == "disPr", "Val"] = disPr
    df.loc[df["Spec"] == "sucPr", "Val"] = sucPr
    df.loc[df["Spec"] == "sucPrNBL", "Val"] = sucPrNBL
    df.to_csv("settings.csv",index=False)
    return "Saved! Please refresh."

with gr.Blocks() as UpdateLimits:
    gr.Markdown("To have the original limits back, click on the save button WITHOUT changing the default inputs.")
    with gr.Row():
        v_min=gr.Number(label="Minimum Velocity (m/s)",minimum=0,value=0.9)
        v_max=gr.Number(label="Maximum Velocity (m/s)",minimum=0,value=6)
    with gr.Row():
        disPr=gr.Number(label="Discharge Pressure Drop (Bar/100m)",minimum=0,value=0.9)
        sucPr=gr.Number(label="Suction Pressure Drop (Bar/100m)",minimum=0,value=0.25)
        sucPrNBL=gr.Number(label="Suction Pressure Drop (Bar/100m), near boiling liquid",minimum=0,value=0.05)
    output = gr.Textbox()
    calc_btn1 = gr.Button("Save")
    calc_btn1.click(
        fn=updateLimits,
        inputs=[v_min,v_max,disPr,sucPr,sucPrNBL],
        outputs = output
    )

@spaces.GPU
def clearHistory():
    df = pd.read_csv("logs.csv",nrows=0)
    df.to_csv("logs.csv",index=False)
    df = pd.read_csv("logs_npsha.csv",nrows=0)
    df.to_csv("logs_npsha.csv",index=False)
    return "Cleared! Please refresh."

with gr.Blocks() as ClearHistory:
    gr.Markdown("Make sure to copy the existing data to a new file before clearing it.")
    output = gr.Textbox()
    calc_btn1 = gr.Button("Clear")
    calc_btn1.click(
        fn=clearHistory,
        inputs=[],
        outputs = output
    )

with gr.Blocks() as Settings:
    gr.Markdown("# Update Limits")
    UpdateLimits.render()
    gr.Markdown("# Clear History")
    ClearHistory.render()

app = gr.TabbedInterface([
    Diameter,MinorLoss,TotalLoss,NPSHa,ScalingPumps,Limits,History,Settings],
    ["Diameter","Minor Loss","Total Loss","NPSHa","Scaling Pumps","Limits","History","Settings"],
    title = "FlowIQ"
)

app.launch(
    server_name="0.0.0.0",
    inbrowser=True,
    favicon_path="AtriumLogo.ico",
    theme=gr.themes.Soft(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.red,
        neutral_hue=gr.themes.colors.stone
    )
)

