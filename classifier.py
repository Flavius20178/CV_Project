import config as cfg

class RuleClassifier:
    
    def __init__(self):
        pass

    def classify(self, f):
        sp = 0.0
        ss = 0.0

        circ = f["circ"]
        if circ > 0.22:
            sp += 4.0
        elif circ > 0.14:
            sp += 2.0
        elif circ < 0.10:
            ss += 2.5

        sol = f["solidity"]
        if sol > 0.58:
            sp += 4.0
        elif sol > 0.45:
            sp += 2.0
        elif sol < 0.38:
            ss += 3.0

        ext = f["extent"]
        if ext > 0.32:
            sp += 3.0
        elif ext > 0.24:
            sp += 1.5
        elif ext < 0.18:
            ss += 3.0

        if "s_mean" in f and "h_mean" in f:
            s_mean = f["s_mean"]
            h_mean = f["h_mean"]
            if s_mean > 45 and 10 <= h_mean <= 32:
                sp += 4.0
            elif s_mean > 35 and 8 <= h_mean <= 34:
                sp += 2.0

            if s_mean < 30:
                ss += 5.5
            elif s_mean < 40:
                ss += 3.5
            if (h_mean < 5 or h_mean > 40) and s_mean < 42:
                ss += 2.0

        if "v_std" in f:
            v_std = f["v_std"]
            if v_std < 16:
                ss += 3.5
            elif v_std < 22:
                ss += 2.5
            elif v_std > 25:
                sp += 1.5

        ed = f["edge_dens"]
        if ed > 0.08:
            sp += 1.5
        elif ed < 0.025:
            ss += 3.0

        rough = f.get("rough", 0.5)
        if rough > 0.7:
            ss += 1.5
        elif rough < 0.3:
            sp += 1.0

        label = "POTATO" if sp > ss else "STONE"
        conf = abs(sp - ss) / (sp + ss + 1e-6)
        return label, float(conf), float(sp), float(ss)