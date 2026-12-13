import {classifyRequestFailure} from './requestState';
export type Color = 'black'|'white'|'gray'|'red'|'orange'|'yellow'|'green'|'blue'|'purple'|'pink'|'brown'|'beige';
export type AttributeField = 'hat'|'upper_clothing'|'lower_clothing'|'handbag'|'backpack';
export type ObjectClass = 'person'|'bicycle'|'car'|'motorcycle'|'bus'|'truck';
export type VehicleValue = {value:string|boolean|string[]|null;evidence_ids:string[]};
export type TimeRange = {start_ms:number;end_ms:number};
export type SearchScope = {camera_ids:string[]|null;video_ids:string[]|null;time_range:TimeRange|null};
export type Condition = {field:AttributeField;present:boolean|null;colors_any:Color[]|null;colors_all:Color[]|null};
export type StructuredQuery = SearchScope & {conditions:Condition[];logic:'and';semantic_query:string|null;object_classes?:ObjectClass[]|null;vehicle_colors?:Color[]|null};
export type AttributeValue = {present:boolean|null;colors:Color[]|null;evidence_ids:string[]};
export type Evidence = {sample_id:string;time_ms:number;image_path:string;bbox_xyxy:[number,number,number,number]};
export type SearchRecord = {schema_version:'1.0';camera_id:string;video_id:string;run_id:string;track_id:string;start_ms:number;end_ms:number;object_type?:'person'|'vehicle';object_class?:ObjectClass;vehicle_attributes?:Record<string,VehicleValue>;attributes:Record<AttributeField,AttributeValue>;description:{text:string;language:'vi';evidence_ids:string[]}|null;evidence:Evidence[]};
export type SampleMedia = {sample_id:string;url:string;metadata:{image_kind:'frame'|'crop'|'unknown';frame_width:number|null;frame_height:number|null};available:boolean};
export type SearchMatch = {record:SearchRecord;matched_conditions:{condition_index:number;evidence_ids:string[]}[];preview_sample_id:string;semantic_score:number|null;match_ratio?:string|null;sample_media:SampleMedia[]};
export type RecordKey={camera_id:string;video_id:string;run_id:string;track_id:string};
export type Diagnostic={code:string;record_key:RecordKey|null;field:string|null;message:string};
export type SearchResponse = {status:'ok'|'needs_clarification'|'not_ready'|'error';interpreted_query:StructuredQuery|null;matches:SearchMatch[];diagnostics:Diagnostic[];total:number;truncated:boolean;snapshot_id:string|null;semantic_status:'disabled'|'ready'|'partial'|'unavailable';dataset_mode:'mock'|'historical'|'real'};
export type Camera = {camera_id:string;name:string};
export type Video = {camera_id:string;video_id:string;video_path:string;width:number;height:number;duration_ms:number;recorded_at:string|null;selected_run_id:string|null;media_available:boolean};
export type Catalog = {dataset_mode:'mock'|'historical'|'real';snapshot_id:string|null;cameras:Camera[];videos:Video[];capabilities:{structured:boolean;semantic:'disabled'|'ready'|'partial'|'unavailable'};diagnostics:Diagnostic[]};
export type Interpretation = {status:'ok'|'needs_clarification'|'error';interpreted_query:StructuredQuery|null;clarification:{reason:string;question:string;unsupported_terms:string[]}|null;unsupported_terms:string[];diagnostics:Diagnostic[]};

export type ProgressStage = { id: string; label: string; status: 'done' | 'processing' | 'pending' | 'failed'; detail?: string };
export type ProcessingStageId = 'upload'|'prepare'|'tracking'|'selection'|'person_attributes'|'person_evidence'|'person_index'|'vehicle_attributes'|'vehicle_evidence'|'vehicle_index'|'privacy';
export type ProcessingStageStatus = 'pending'|'running'|'completed'|'failed'|'blocked'|'unknown';
export type ProcessingStage = {
  branch?: 'shared'|'person'|'vehicle'|'privacy';
  depends_on?: ProcessingStageId[];
  id: ProcessingStageId;
  status: ProcessingStageStatus;
  percent: number|null;
  retryable?: boolean;
  metrics: Record<string, unknown>;
  error: {code:string;message:string}|null;
  started_at: string|null;
  finished_at: string|null;
  attempt: number;
};
export type ProcessingProgress={asset_id:string;revision:number;updated_at:string|null;measured:boolean;stages:ProcessingStage[]};
export type WorkspaceAsset={asset_id:string;title:string;width:number;height:number;duration_ms:number|null;source_camera_id:string|null;source_video_id:string|null;processing_status:'indexed_mock'|'partial'|'pending'|'processing'|'failed';processing_error:string|null;privacy_status:'pending'|'processing'|'ready'|'failed'|null;privacy_error:string|null;media_url:string|null;media_available:boolean;privacy_ready?:boolean;processing_progress?:ProcessingProgress;progress_step?:'upload'|'storage'|'tracking'|'vlm_attributes'|'indexing'|'ready'|'failed'|null;progress_pct?:number|null;progress_message?:string|null;progress_stages?:ProgressStage[]|null};
export type WorkspaceCamera={camera_id:string;name:string;asset_ids:string[];recorded_start_time:string;viewer_id:string;playback_asset_id:string|null;playback_seconds:number;playback_updated_at:number|null};
export type WorkspaceCatalog={version:number;cameras:WorkspaceCamera[];assets:WorkspaceAsset[];ready:boolean;dataset_mode:'mock'|'historical'|'real';snapshot_id:string|null;capabilities:{structured:boolean;semantic:'disabled'|'ready'|'partial'|'unavailable'};diagnostics:Diagnostic[];uploads?:Array<{asset_id:string;title:string;processing_progress:ProcessingProgress}>};
export type PlaylistContext={camera_id:string;camera_name:string;asset_id:string;position:number;offset_ms:number|null;local_time_range:TimeRange|null;matched_conditions:{condition_index:number;evidence_ids:string[]}[];preview_sample_id:string;preview_time_ms:number|null;video_time_ms:number|null;semantic_score:number|null};
export type WorkspaceMatch=SearchMatch&{playlist_contexts:PlaylistContext[];person_group_id?:string};
export type Coverage={selected_cameras:number;playlist_entries:number;indexed_entries:number;unindexed_entries:number;relevant_unindexed_entries:number;scanned_entries:number;timeline_incomplete:boolean;partial:boolean};
export type RankingSummary={filtered_count:number;ranked_count:number;unranked_count:number;fingerprint:string|null;elapsed_ms:number};
export type WorkspaceSearchResponse=Omit<SearchResponse,'matches'>&{matches:WorkspaceMatch[];workspace_version:number;coverage:Coverage;ranking_summary:RankingSummary|null};
export type WorkspaceQueryResponse=(Omit<WorkspaceSearchResponse,'status'>&{status:'ok'|'not_ready'|'error'})|{status:'needs_clarification';clarification:string;workspace_version:number};
export type Account={id:string;email:string;name:string;role:'staff'|'admin'};
export type StaffAccount=Account&{is_active:boolean;phone:string;hometown:string;birth_date:string};
export type AccessRequest = {
  id: string;
  requester_id: string;
  requester_name?: string;
  requester_email?: string;
  camera_id: string;
  asset_id: string;
  start_ms: number;
  end_ms: number;
  reason: string;
  case_reference: string;
  status: 'pending' | 'approved' | 'rejected' | 'revoked' | 'expired';
  decision_reason: string | null;
  expires_at: number | null;
  created_at: number;
  decided_at: number | null;
  decided_by: string | null;
  decider_name?: string | null;
};
export type RequestEvent = {
  actor_id: string;
  actor_name: string;
  action: 'approved' | 'rejected' | 'revoked';
  reason: string;
  created_at: number;
};
export type Session={user:Account;csrf_token:string};
let csrfToken='';
export const rememberSession=(session:Session|null)=>{csrfToken=session?.csrf_token??'';};

export class ApiError extends Error{constructor(readonly status:number,readonly code:string,readonly detail:string,readonly retryAfterMs?:number){super(apiMessage(status,code,detail));this.name='ApiError';}}
const accessRequestMessages: Record<string, string> = {
  invalid_access_scope: 'Khoảng thời gian không hợp lệ hoặc vượt độ dài video. Kiểm tra thời điểm bắt đầu và kết thúc.',
  access_scope_too_long: 'Mỗi yêu cầu chỉ được chọn tối đa 10 phút video.',
  ambiguous_access_scope: 'Có nhiều video trùng mã nguồn. Tạo lại yêu cầu từ danh mục để chọn đúng video.',
  invalid_access_request: 'Thông tin yêu cầu không hợp lệ. Kiểm tra video, thời gian và lý do (ít nhất 15 ký tự).',
  request_not_pending: 'Yêu cầu đã được xử lý hoặc không còn chờ duyệt. Danh sách sẽ được cập nhật.',
  request_not_approved: 'Yêu cầu không còn ở trạng thái được duyệt. Danh sách sẽ được cập nhật.',
};
function apiMessage(status:number,code:string,detail:string){if(accessRequestMessages[code])return accessRequestMessages[code];if(code==='timeout')return 'Yêu cầu quá thời gian chờ. Trạng thái máy chủ chưa được xác nhận; tải lại danh mục trước khi thử lại.';if(code==='aborted')return 'Yêu cầu đã bị hủy. Máy chủ có thể đã nhận tệp; tải lại danh mục để xác nhận.';if(code==='network')return 'Không thể kết nối tới máy chủ. Kiểm tra kết nối rồi thử lại.';if(code==='invalid_response')return 'Máy chủ trả về phản hồi không đọc được. Tải lại danh mục trước khi thử lại.';if(code==='invalid_credentials')return 'Thông tin đăng nhập không đúng hoặc tài khoản không thuộc vai trò này.';if(status===401)return 'Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.';if(status===403)return 'Bạn không có quyền thực hiện thao tác này.';const friendly:Record<string,string>={invalid_scope:'Phạm vi camera không hợp lệ. Chọn camera trong danh mục.',invalid_search_request:'Điều kiện tìm kiếm không hợp lệ. Kiểm tra thuộc tính và thời gian.',media_not_found:'Không tìm thấy media nguồn.',media_unavailable:'Media hiện không khả dụng.',version_conflict:'Danh mục vừa thay đổi. Đã làm mới; hãy kiểm tra lại lựa chọn.',processing_queue_full:'Máy chủ đang xử lý đủ số video cho phép. Video đang chờ sẽ tự động thử lại.',workspace_search_busy:'Đang có nhiều lượt tìm kiếm. Hãy thử lại sau ít phút.'};if(status===429)return friendly[code]??'Máy chủ đang bận. Video sẽ được thử lại tự động.';if(status===422)return friendly[code]??'Dữ liệu gửi lên không hợp lệ. Kiểm tra lựa chọn và thử lại.';if(status===500)return 'Máy chủ gặp lỗi khi xử lý. Giữ nguyên câu hỏi và thử lại sau.';if(status>=500)return friendly[code]??`Dịch vụ tạm thời không sẵn sàng (${status}). Thử lại sau.`;return friendly[code]??(detail||`Yêu cầu thất bại (${status}).`);}
async function request<T>(url:string, init:RequestInit = {},timeoutMs=20_000):Promise<T>{
 const controller=new AbortController(),externalSignal=init.signal;let timedOut=false;
 const abortFromCaller=()=>controller.abort();if(externalSignal?.aborted)controller.abort();else externalSignal?.addEventListener('abort',abortFromCaller,{once:true});
 const timer=window.setTimeout(()=>{timedOut=true;controller.abort();},timeoutMs);
 try{let response:Response;try{response=await fetch(url,{...init,credentials:'same-origin',signal:controller.signal,headers:{'Content-Type':'application/json',...(init.method&&init.method!=='GET'&&csrfToken?{'X-CSRF-Token':csrfToken}:{}),...init.headers}});}catch(error){const code=classifyRequestFailure(timedOut,Boolean(externalSignal?.aborted));if(code==='aborted')throw error;throw new ApiError(0,code,code);}
  if(!response.ok){let code='',detail='';try{const body=await response.json();if(typeof body.detail==='string'){detail=body.detail;code=body.detail;}else if(Array.isArray(body.detail)){code=url.startsWith('/api/v1/access-requests')?'invalid_access_request':'invalid_search_request';detail='Request validation failed';}}catch(error){if(timedOut)throw new ApiError(0,'timeout','timeout');if(externalSignal?.aborted)throw error;}throw new ApiError(response.status,code,detail);}
  try{return await response.json() as T;}catch(error){if(timedOut)throw new ApiError(0,'timeout','timeout');if(externalSignal?.aborted)throw error;throw new ApiError(response.status,'invalid_response','The server response could not be read.');}
 }finally{window.clearTimeout(timer);externalSignal?.removeEventListener('abort',abortFromCaller);}
}
export const getCatalog=(signal?:AbortSignal)=>request<Catalog>('/api/v1/search/catalog',{signal},12_000);
export async function getSession():Promise<Session|null>{try{const session=await request<Session>('/api/v1/auth/me');rememberSession(session);return session;}catch(error){if(error instanceof ApiError&&(error.status===401||error.status===403)){rememberSession(null);return null;}throw error;}}
export async function signIn(email:string,password:string,role:Account['role']):Promise<Session>{const session=await request<Session>('/api/v1/auth/login',{method:'POST',body:JSON.stringify({email,password,role})});rememberSession(session);return session;}
export async function signOut(){await request<{ok:boolean}>('/api/v1/auth/logout',{method:'POST'});rememberSession(null);}
export const getStaffAccounts=()=>request<StaffAccount[]>('/api/v1/admin/staff');
export const createStaffAccount=(account:{name:string;email:string;password:string;phone:string;hometown:string;birth_date:string})=>request<StaffAccount>('/api/v1/admin/staff',{method:'POST',body:JSON.stringify(account)});
export const updateStaffAccount=(id:string,changes:{name?:string;email?:string;password?:string;is_active?:boolean;phone?:string;hometown?:string;birth_date?:string})=>request<StaffAccount>(`/api/v1/admin/staff/${encodeURIComponent(id)}`,{method:'PATCH',body:JSON.stringify(changes)});
export const deactivateStaffAccount=(id:string)=>request<StaffAccount>(`/api/v1/admin/staff/${encodeURIComponent(id)}`,{method:'DELETE'});
export const sendAccessRequest=(data:{camera_id:string;asset_id:string;start_ms:number;end_ms:number;reason:string;case_reference?:string})=>request<AccessRequest>('/api/v1/access-requests',{method:'POST',body:JSON.stringify(data)});
export const fetchAccessRequests=(signal?:AbortSignal)=>request<AccessRequest[]>('/api/v1/access-requests',{signal,cache:'no-store'});
export const decideAccessRequest=(id:string,decision:'approved'|'rejected',reason:string,hours:number)=>request<AccessRequest>(`/api/v1/access-requests/${encodeURIComponent(id)}/decision`,{method:'POST',body:JSON.stringify({decision,reason,hours})});
export const revokeAccessRequest=(id:string,reason:string)=>request<AccessRequest>(`/api/v1/access-requests/${encodeURIComponent(id)}/revoke`,{method:'POST',body:JSON.stringify({reason})});
export const getAccessRequests = fetchAccessRequests;
export const getRequestHistory = (id: string) =>
  request<RequestEvent[]>(`/api/v1/access-requests/${encodeURIComponent(id)}/history`);
export async function transcribeAudio(audio: Blob, language: 'vi' | 'en', signal?: AbortSignal) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await request<{ text: string }>(`/api/v1/audio/transcriptions?language=${language}`, {
        method: 'POST', body: audio, headers: { 'Content-Type': audio.type }, signal,
      }, 70_000);
    } catch (problem) {
      if (!(problem instanceof ApiError) || problem.status !== 429 || problem.code !== 'transcription_busy' || attempt >= 59) throw problem;
      if (signal?.aborted) throw signal.reason ?? new DOMException('Aborted', 'AbortError');
      await new Promise<void>((resolve, reject) => {
        const onAbort = () => { window.clearTimeout(timer); reject(signal?.reason ?? new DOMException('Aborted', 'AbortError')); };
        const timer = window.setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, 5_000);
        signal?.addEventListener('abort', onAbort, { once: true });
      });
    }
  }
}
export const getWorkspaceCatalog=(signal?:AbortSignal)=>request<WorkspaceCatalog>('/api/v1/workspace/catalog',{signal},12_000);
export const queryWorkspace=(text:string,cameraIds:string[]|null,timeRange:TimeRange|null,workspaceVersion:number,signal?:AbortSignal,limit=20)=>request<WorkspaceQueryResponse>('/api/v1/workspace/query',{method:'POST',body:JSON.stringify({text,scope:{camera_ids:cameraIds,video_ids:null,time_range:timeRange},limit,workspace_version:workspaceVersion}),signal},60_000);
const mutateWorkspace=(url:string,method:string,body:unknown)=>request<WorkspaceCatalog>(url,{method,body:JSON.stringify(body)},30_000);
export const createWorkspaceCamera=(name:string,expectedVersion:number,assetIds:string[]=[],recordedStartTime='00:00:00')=>mutateWorkspace('/api/v1/workspace/cameras','POST',{name,expected_version:expectedVersion,asset_ids:assetIds,recorded_start_time:recordedStartTime});
export const renameWorkspaceCamera=(cameraId:string,name:string,expectedVersion:number,recordedStartTime?:string)=>mutateWorkspace(`/api/v1/workspace/cameras/${encodeURIComponent(cameraId)}`,'PATCH',{name,expected_version:expectedVersion,...(recordedStartTime === undefined ? {} : {recorded_start_time:recordedStartTime})});
export const saveWorkspaceCameraPlayback=(cameraId:string,assetId:string,seconds:number)=>request<Pick<WorkspaceCamera,'camera_id'|'playback_asset_id'|'playback_seconds'|'playback_updated_at'>>(`/api/v1/workspace/cameras/${encodeURIComponent(cameraId)}/playback`,{method:'PUT',body:JSON.stringify({asset_id:assetId,seconds})});
export const deleteWorkspaceCamera=(cameraId:string,expectedVersion:number)=>mutateWorkspace(`/api/v1/workspace/cameras/${encodeURIComponent(cameraId)}?expected_version=${expectedVersion}`,'DELETE',{expected_version:expectedVersion});
export const saveWorkspacePlaylist=(cameraId:string,assetIds:string[],expectedVersion:number)=>mutateWorkspace(`/api/v1/workspace/cameras/${encodeURIComponent(cameraId)}/playlist`,'PUT',{asset_ids:assetIds,expected_version:expectedVersion});
export const uploadWorkspaceAsset=(file:File,onProgress:(loaded:number,total:number)=>void,onPreparing:()=>void,signal?:AbortSignal,uploadId?:string)=>new Promise<WorkspaceCatalog&{imported_asset_id:string}>((resolve,reject)=>{const xhr=new XMLHttpRequest();xhr.open('POST',`/api/v1/workspace/assets?filename=${encodeURIComponent(file.name)}${uploadId?`&upload_id=${encodeURIComponent(uploadId)}`:''}`);xhr.setRequestHeader('Content-Type','application/octet-stream');if(csrfToken)xhr.setRequestHeader('X-CSRF-Token',csrfToken);xhr.timeout=600_000;let settled=false;const removeAbort=()=>signal?.removeEventListener('abort',abort);const finish=(action:()=>void)=>{if(settled)return;settled=true;removeAbort();action();};const abort=()=>xhr.abort();xhr.upload.onprogress=e=>onProgress(e.loaded,e.total||file.size);xhr.upload.onload=onPreparing;xhr.onload=()=>finish(()=>{if(xhr.status>=200&&xhr.status<300){try{const value=JSON.parse(xhr.responseText) as WorkspaceCatalog&{imported_asset_id:string};if(!Number.isInteger(value.version)||!Array.isArray(value.cameras)||!Array.isArray(value.assets)||typeof value.imported_asset_id!=='string')throw new Error('invalid import response');resolve(value);}catch{reject(new ApiError(xhr.status,'invalid_response','Invalid import response.'));}}else{let detail='Upload failed',code='';try{const body=JSON.parse(xhr.responseText);if(typeof body.detail==='string'){detail=body.detail;code=body.detail;}}catch{/* ignore malformed error bodies */}const retryAfterSeconds=Number(xhr.getResponseHeader('Retry-After'));const retryAfterMs=Number.isFinite(retryAfterSeconds)&&retryAfterSeconds>0?Math.min(retryAfterSeconds*1000,120000):undefined;reject(new ApiError(xhr.status,code,detail,retryAfterMs));}});xhr.onerror=()=>finish(()=>reject(new ApiError(0,'network','Network error')));xhr.ontimeout=()=>finish(()=>reject(new ApiError(0,'timeout','timeout')));xhr.onabort=()=>finish(()=>reject(new ApiError(0,'aborted','aborted')));if(signal?.aborted){reject(new ApiError(0,'aborted','aborted'));return;}signal?.addEventListener('abort',abort,{once:true});xhr.send(file);});
export const getUploadProgress=(id:string,signal?:AbortSignal)=>request<ProcessingProgress>(`/api/v1/workspace/uploads/${encodeURIComponent(id)}/progress`,{signal},10_000);
export type ResumeStage = 'upload'|'main'|'prepare'|'privacy'|'tracking'|'selection'|'attributes'|'evidence'|'index'|'person_attributes'|'person_evidence'|'person_index'|'vehicle_attributes'|'vehicle_evidence'|'vehicle_index';
export const resumeWorkspaceAsset=(id:string,stage:ResumeStage,signal?:AbortSignal)=>request<WorkspaceCatalog>(`/api/v1/workspace/assets/${encodeURIComponent(id)}/resume?stage=${encodeURIComponent(stage)}`,{method:'POST',signal},600_000);
export const deleteWorkspaceAsset=(assetId:string)=>mutateWorkspace(`/api/v1/workspace/assets/${encodeURIComponent(assetId)}`,'DELETE',{});
export const videoUrl=(cameraId:string,videoId:string)=>
 `/api/v1/search/cameras/${encodeURIComponent(cameraId)}/videos/${encodeURIComponent(videoId)}/media`;
export type TrackBox = { frame_id: number; time_ms: number; bbox_xyxy: [number, number, number, number] };
export const getTrackBoxes = (trackId: string, signal?: AbortSignal) =>
  request<{ track_id: string; boxes: TrackBox[] }>(`/api/v1/workspace/tracks/${encodeURIComponent(trackId)}/boxes`, { signal }, 10_000)
    .then(data => data.boxes)
    .catch(() => [] as TrackBox[]);

export type AgentChatResponse = {
  session_id?: string;
  response: string;
  analysis: string;
  matches?: WorkspaceMatch[];
  guardrail_blocked?: boolean;
  guardrail_info?: Record<string, unknown>;
};
export type ChatSessionSummary = { id: string; title: string; created_at: number; updated_at: number };
export type ChatHistoryTurn = {
  message: string;
  camera_ids: string[] | null;
  time_range: TimeRange | null;
  response: AgentChatResponse;
  created_at: number;
};
export type ChatSession = ChatSessionSummary & { turns: ChatHistoryTurn[] };
export const listChatSessions = (signal?: AbortSignal) => request<ChatSessionSummary[]>('/api/v1/chat/sessions', { signal });
export const getChatSession = (id: string, signal?: AbortSignal) => request<ChatSession>(`/api/v1/chat/sessions/${encodeURIComponent(id)}`, { signal });
export const chatWithAgent = (
  message: string,
  signal?: AbortSignal,
  cameraIds?: string[] | null,
  timeRange?: TimeRange | null,
  sessionId?: string | null,
  saveHistory = false,
) =>
  request<AgentChatResponse>(
    '/api/v1/chat',
    {
      method: 'POST',
      body: JSON.stringify({
        message,
        camera_ids: cameraIds ?? null,
        time_range: timeRange ?? null,
        session_id: sessionId ?? null,
        save_history: saveHistory,
      }),
      signal,
    },
    120_000,
  );

export type LlmStatus = {
  online: boolean;
  model: string;
  endpoint?: string;
  latency_ms?: number | null;
  error?: string | null;
  checked_at?: string;
};

export const getLlmStatus = (force = false, signal?: AbortSignal) =>
  request<LlmStatus>(`/api/v1/llm/status${force ? '?force=true' : ''}`, { signal }, 6_000);

export type AdminDashboardData = {
  llm: LlmStatus;
  vlm: {
    online: boolean;
    latency_ms: number | null;
    model: string;
    endpoint: string;
    api_type: string;
    vehicle_color_model: string;
    tracking_model: string;
    device: string;
  };
  qdrant: {
    status: string;
    collection: string;
    collection_status?: 'ready' | 'not_initialized' | 'unavailable' | string;
    points_count: number;
    embedding_model?: string;
    error?: string;
  };
  redis: {
    status: string;
    backend: string;
  };
  users: {
    total: number;
    staff_active: number;
    staff_inactive: number;
    admins: number;
  };
  requests: {
    total: number;
    pending: number;
    approved: number;
    rejected: number;
    revoked: number;
  };
};

export const getAdminDashboard = (force = false, signal?: AbortSignal) =>
  request<AdminDashboardData>(`/api/v1/admin/dashboard${force ? '?force=true' : ''}`, { signal }, 10_000);

