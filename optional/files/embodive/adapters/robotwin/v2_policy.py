"""RGB-D surface, grounding and stack feedback upgrade on the frozen joint servo."""
import difflib
import json
import re
from threading import Thread
import numpy as np
from ...core import EmboDiveAgent
from ...core.executor import Skill, execute_skills
from ...core.recovery import retry_grasp
from .servo import Controller as Servo, Limit, stream
from .v2_scene import observe


def color(c):
    r,g,b=c
    if max(c)-min(c)<45:
        return "dark" if max(c)<95 else "neutral"
    return ("red","green","blue")[int(np.argmax(c))]


def order(words,objects):
    colors={color(a["rgb"]) for a in objects}-{"neutral","dark"}
    hints=[]
    if "stack" in words or "stacking" in words:
        for word in words[words.index("stack")+1:] if "stack" in words else words:
            if word in colors:
                hints.append(word)
            elif len(word)>3:
                hints.extend(difflib.get_close_matches(word, sorted(colors),n=1,cutoff=.86))
    return hints


def chat(instruction, objects):
    words=re.findall(r"[a-z]+",instruction.lower())
    stack="stack" in words or "stacking" in words
    near=any(w in words for w in ("beside","adjacent","next","alongside"))
    hints=order(words,objects)
    prompt=("Ground an instruction in measured RGB-D components. Output the source index first, "
        "then verb, destination index, spatial relation, extra action and grasp, separated by |. "
        "Select the item to move, not the support. The shorter broad platform, large plate, "
        "scale, stand or colored mat is normally the destination. A handheld phone is a thin slab. "
        "A press uses X as destination. For a stack A on B, source=A, destination=B. "
        "Use CENTER when the base must be moved to center first, LIFT if the other arm lifts the container. "
        "Choose RIM for vessels wider than the 85 mm gripper, BODY otherwise. "
        "Each item has dimensions length, width, height in mm. Prefer the interpretation consistent with measured geometry.")
    desc=[dict(index=i,surface=o["shape"],color=color(o["rgb"]),rgb=o["rgb"],
              dimensions=np.rint(np.array([*o["size"],o["h"]])*1000).astype(int).tolist(),
              center=np.rint(np.array(o["xy"])*1000).astype(int).tolist())
              for i,o in enumerate(objects)]
    relation='("BESIDE" | "ON" | "IN")' if near else ('"ON"' if stack else '("ON" | "IN")')
    follow='"CENTER"' if stack and "center" in words else ('"LIFT"' if "lift" in words else '"NONE"')
    press=bool(set(words)&{"press","click","push","tap"}) and not bool(set(words)&{"place","move","pick"})
    rules=[]
    for i in range(len(objects)):
        src=json.dumps(str(i))
        if press:
            rules.append(src+' "|PRESS|X|NONE|NONE|BODY"')
        else:
            dest=' | '.join(json.dumps(str(j)) for j in range(len(objects)) if j!=i) or '"X"'
            rules.append(src+' "|MOVE|" ('+dest+') "|" '+relation+' "|" '+follow+' "|" ("BODY" | "RIM")')
    user=instruction+"\n"+json.dumps(desc)
    if stack and len(hints)>=2:
        user+="\nStack relation after fuzzy color matching: move "+hints[0]+" (SOURCE) onto "+hints[1]+" (BASE). Return SOURCE index first."
    return dict(model="Qwen3.8-27B-UD-Q4_K_M", temperature=0, seed=2026, stream=True,
                max_tokens=96, cache_prompt=False, grammar="root ::= "+" | ".join(rules),
                messages=[dict(role="system",content=prompt),dict(role="user",content=user)])


class Controller(Servo):
    def ik(self,k,p,yaw):
        err,q,tilt=super().ik(k,p,yaw)
        # Preserve gripper orientation in transit. Equivalent yaw branches
        # during empty approach are no longer equivalent with a payload.
        if self.goals[k][1]<.3 or getattr(self,"directed",None) is not None:
            prev=self.goals[k][0][-1]
            variants=[a for a in (q[-1],q[-1]+np.pi,q[-1]-np.pi) if self.kin.qmin[-1]<=a<=self.kin.qmax[-1]]
            if variants:
                q[-1]=min(variants,key=lambda a:abs(a-prev))
                if getattr(self,"directed",None) is not None:
                    def match(v):
                        alt=q.copy()
                        alt[-1]=v
                        direction=self.arms[k]["base_rot_w"]@self.kin.fk_tcp_base(alt)[1][:,0]
                        return self.directed*direction[0]+.02*abs(v-prev)
                    q[-1]=min(variants,key=match)
        return err,q,tilt

    def side_press(self,k,o):
        # An upright surface needs a force along its normal, below the upper edge.
        a=o["yaw"]
        normal=np.array([-np.sin(a),np.cos(a)])
        if normal[1]>0:
            normal=-normal
        center=np.array(o["xy"])
        above=center+normal*.069
        self.grip(k,0.)
        self.move(k,above,o["h"]+.042,a,0.,"clear_panel")
        face=o.get("face_height") or o["h"]*.5
        self.move(k,above,face-.005,a+np.pi/2,0.,"align_face",.068)
        self.move(k,center-normal*.012,face-.006,a+np.pi/2,0.,"press_face",.031)
        for _ in range(7):
            self.tick("press_hold",k)

    def approach(self,k,o,rim):
        if o.get("shape")=="large container with high bridge":
            return np.array(o["top_xy"]),o["yaw"]+np.pi/2
        return super().approach(k,o,rim)

    def relocate_base(self,goal):
        for _ in range(6):
            self.tick("base_settle")
        seen=observe(self.camera(),list(self.arms.values()))["candidates"]
        near=[a for a in seen if np.linalg.norm(a["xy"])<.10 and abs(a["h"]-goal["h"])<.025]
        if near:
            def cost(a):
                return np.linalg.norm(np.subtract(a["rgb"],goal["rgb"]))/255+np.linalg.norm(a["xy"])
            current=min(near,key=cost)
        else:
            current=dict(goal,xy=[0.,0.])
        self.event("base_reobserve",candidates=seen,found=bool(near),selected=current)
        return current

    def transfer(self,k,o,dst,relation,rim,only_lift=False):
        if not only_lift and o.get("shape")=="open round rim":
            rim=min(o["size"])>.083
        xy,yaw=self.approach(k,o,rim)
        h=o["h"]
        level=max(.012,h-.014 if rim else min(h*.48,.065))
        if o["shape"]=="slim slab":
            level=max(.005,h*.36)
        if only_lift and o["shape"]=="large container with high bridge":
            level=h-.016
        hover=max(.122,h+.064)
        self.move(k,xy,hover,yaw,1.,"pregrasp")

        def try_grasp(attempt):
            self.move(k,xy,level,yaw,1.,"grasp",.064)
            width=self.grip(k,0.)
            self.move(k,xy,hover,yaw,0.,"lift",.068)
            held=self.read(k)["gripper_width_m"]
            self.event("lift_feedback",close_width=width,held_width=held,attempt=attempt)
            return held > .0025

        def relocalize():
            nonlocal o, xy, yaw, level
            self.grip(k,1.)
            self.park(k)
            new=observe(self.camera(),list(self.arms.values()))["candidates"]
            near=[a for a in new if np.linalg.norm(np.subtract(a["xy"],o["xy"]))<.10]
            if near:
                o=min(near,key=lambda a:np.linalg.norm(np.subtract(a["xy"],o["xy"])))
                xy,yaw=self.approach(k,o,rim)
            level=max(.010,level-.008)
            self.event("relocalize",objects=new,xy=xy)
            self.move(k,xy,hover,yaw,1.,"retry_approach")

        # The v2 servo proceeds after the second lift even if feedback is inconclusive.
        retry_grasp(try_grasp, relocalize)
        if only_lift:
            return
        to=np.array(dst["xy"])
        drop=max(.023,level+dst["h"]+.014)
        if o["shape"]=="square top":
            drop=level+dst["h"]+.005
        if dst.get("shape")=="broad platform":
            to=np.array(dst["top_xy"])
        if dst.get("shape")=="large container with high bridge":
            direction=np.array([np.cos(dst["yaw"]),np.sin(dst["yaw"])])
            if direction[1]>0:
                direction=-direction
            to+=direction*dst["size"][0]*.22
            drop-=.038
        if relation=="BESIDE":
            vec=xy-to
            to+=vec/max(np.linalg.norm(vec),.001)*(min(dst["size"])*.5+min(o["size"])*.5+.025)
            drop=level+.016
        if rim:
            to+=xy-np.array(o["xy"])
        place_yaw=yaw
        if (not rim and relation=="ON" and dst.get("size") and dst["h"]<.02
            and o["size"][0]>1.35*o["size"][1] and dst["size"][0]>1.35*dst["size"][1]):
            # Fit a long item onto a narrow planar support, modulo gripper symmetry.
            place_yaw=dst["yaw"]
            self.event("align_footprint",yaw=place_yaw)
        transit=max(hover,drop+.048)
        if transit>hover+.004:
            self.move(k,xy,transit,yaw,0.,"clear")
        if o.get("low_end") and dst.get("shape")=="flat mat" and dst["size"][0]>2*dst["size"][1]:
            # Disambiguate the axial 180-degree symmetry by aligning the lower
            # end of a long asymmetric object toward the left end of the mat.
            direction=self.arms[k]["base_rot_w"]@self.kin.fk_tcp_base(self.read(k)["qpos"])[1][:,0]
            long_axis=np.array([np.cos(yaw),np.sin(yaw)])
            self.directed=o["low_end"]*np.sign(long_axis@direction[:2])
            self.event("directed_axis",low_end=o["low_end"],relative=self.directed)
        if o["shape"]=="slim slab" and dst.get("h",0)>h*3:
            # Approach a slanted holder from the front rather than its high back.
            direction=np.array([np.cos(dst["yaw"]),np.sin(dst["yaw"])])
            if direction[1]<0:
                direction=-direction
            to-=direction*dst["size"][0]*.40
            place_yaw=dst["yaw"]
            drop=dst["h"]*.56
            transit=dst["h"]+.04
        self.move(k,to,transit,place_yaw,0.,"carry",.048 if rim or o["shape"]=="slim slab" else .078)
        self.move(k,to,drop,place_yaw,0.,"lower",.056)
        self.grip(k,1.)
        self.move(k,to,transit,place_yaw,1.,"retreat")
        self.directed=None

    def execute(self,text,objects,connection):
        if not objects:
            objects=observe(self.camera(),list(self.arms.values()))["candidates"]
        if not objects:
            self.status="no RGB-D target"
            return
        agent = EmboDiveAgent()
        th=Thread(target=stream,args=(chat(text,objects),connection,self.model))
        th.start()
        while "src" not in self.model and th.is_alive():
            self.tick("wait_source")
        if "error" in self.model:
            raise RuntimeError(self.model["error"])
        if "src" not in self.model or not 0 <= self.model["src"] < len(objects):
            raise ValueError("Missing or invalid preview index")
        agent.receive("source", self.model["src"])
        o=objects[agent.preview_source]
        k=self.select(o["xy"])
        self.event("source_bound",arm=k,index=self.model["src"],object=o)
        self.move(k,o["xy"],max(.122,o["h"]+.064),o["yaw"],1.,"stream_hover")
        while th.is_alive():
            self.tick("wait_done",k)
        th.join()
        if "error" in self.model:
            raise RuntimeError(self.model["error"])
        if "latency_s" not in self.model:
            raise RuntimeError("Missing SSE completion")
        agent.receive("done", self.model["raw"])

        def commit(raw):
            src, verb, dest, relation, after, how = raw.strip().split("|")
            if int(src) != agent.source or verb not in ("PRESS", "MOVE"):
                raise ValueError("Inconsistent source or unsupported skill")
            if dest != "X" and not 0 <= int(dest) < len(objects):
                raise ValueError("Invalid destination index")
            self.event("commit", raw=raw)
            skill = Skill("PLACE" if verb == "MOVE" else verb, src, relation, dest)

            def transfer(item, rel, dst, index, total):
                return self._place(text, objects, k, o, item, dst, rel, after, how)

            def interact(op, item, dst):
                self._press(k, o)
                return True

            execute_skills([skill], transfer, interact)

        agent.run(commit)

    def _press(self, k, o):
        if o["shape"]=="upright thin panel":
            self.side_press(k,o)
            return
        self.grip(k,0.)
        self.move(k,o["top_xy"],o["h"]+.037,o["yaw"],0.,"align")
        self.move(k,o["top_xy"],max(o["h"]-.016,.004),o["yaw"],0.,"press",.035)
        for _ in range(8):
            self.tick("press_hold",k)

    def _place(self, text, objects, k, o, src, dest, relation, after, how):
        if dest=="X" or dest==src:
            self.status="unresolved destination"
            self.park(k)
            return False
        goal=objects[int(dest)]
        supports={"flat mat","thin support","broad platform"}
        if ((o["shape"] in supports and goal["shape"] not in supports and relation=="ON")
                or (goal["shape"]=="slim slab" and o["h"]>goal["h"]*3 and "stand" in text.lower())):
            self.event("repair_support",raw_source=src,source=dest,base=src)
            o,goal=goal,o
        hints=order(re.findall(r"[a-z]+",text.lower()),objects)
        if (len(hints)>=2 and hints[0]!=hints[1] and color(o["rgb"])==hints[1]
                and color(goal["rgb"])==hints[0]):
            self.event("repair_inverted_stack",raw_source=src,source=dest,base=src,colors=hints)
            o,goal=goal,o
        if after=="CENTER":
            self.park(k)
            base=self.select(goal["xy"],[0.,0.])
            self.transfer(base,goal,{"xy":[0.,0.],"h":0.},"ON",False)
            self.park(base)
            goal=self.relocate_base(goal)
        chosen=self.select(o["xy"],goal["xy"])
        if chosen!=k and after!="CENTER":
            self.park(k)
        k=chosen
        if goal.get("shape")=="open round rim" and o.get("shape")=="open round rim" and "stack" in text.lower():
            # Use measured radii to choose rim grasps even if the model chose BODY.
            how="RIM" if o["size"][0]>.083 else how
        self.transfer(k,o,goal,relation,how=="RIM")
        if after=="LIFT":
            self.park(k)
            self.transfer("right" if k=="left" else "left",goal,None,None,True,True)
        for _ in range(10):
            self.tick("settle",k)
        return True


def run(text,limit,scene,arms,read,apply,camera,connection):
    ctl=Controller(limit,scene["table"],arms,read,apply,camera)
    try:
        ctl.execute(text,scene["candidates"],connection)
    except Limit:
        ctl.status="step limit"
    tr=ctl.trace
    model=ctl.model
    first=next((s["t"] for s in tr if s["phase"]=="stream_hover"),None)
    advance=[s for s in tr if s["phase"]=="stream_hover" and s["pending"]]
    info=dict(stop=ctl.status, model_calls=int(bool(model)), model_s=model.get("latency_s"),
              source_s=model.get("source_s"), first_command_s=first,
              overlapping_commands=len(advance), control_hz=(len(tr)-1)/(tr[-1]["t"]-tr[0]["t"]) if len(tr)>1 else None)
    return info,tr,ctl.events,model
