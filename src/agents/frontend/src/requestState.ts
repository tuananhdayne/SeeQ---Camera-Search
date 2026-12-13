export function acquireSingleFlight(lock:{current:boolean}):(()=>void)|null{
 if(lock.current)return null;
 lock.current=true;let released=false;
 return ()=>{if(!released){released=true;lock.current=false;}};
}

export function classifyRequestFailure(timedOut:boolean,callerAborted:boolean):'timeout'|'aborted'|'network'{
 if(timedOut)return 'timeout';
 if(callerAborted)return 'aborted';
 return 'network';
}
