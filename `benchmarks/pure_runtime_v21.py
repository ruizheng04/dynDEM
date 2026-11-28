def _total_energy(A,b,u,Ad,bd,d):
    return float(.5*u@(A@u)-b@u+.5*d@(Ad@d)-bd@d)
