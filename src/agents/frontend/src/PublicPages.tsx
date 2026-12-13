import BrandWordmark from './BrandWordmark';
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { ApiError, signIn, type Account, type Session } from './api';
import { useI18n, type Locale } from './locale';
import { navigateTo } from './navigation';
import { ThemeToggle, type ThemeMode } from './ThemeSelector';
import './public-pages.css';

const copy = {
  vi: {
    navLogin: 'Đăng nhập', language: 'Ngôn ngữ',
    navWhy: 'Bài toán', navWorkflow: 'Trải nghiệm', navCapabilities: 'Nền tảng', navFaq: 'FAQ',
    title: 'Từ nhiều giờ ghi hình,', titleAccent: 'đến đúng đoạn cần xem.',
    lead: 'SEEQ là nền tảng tìm kiếm trong video camera đã xử lý. Chỉ cần mô tả những dấu hiệu bạn nhớ, hệ thống gợi ý khung hình liên quan cùng camera và thời điểm xuất hiện, để bạn mở lại video nguồn và tự đối chiếu.',
    loginCta: 'Trải nghiệm ngay', searchCta: 'Mở trang tìm kiếm',
    whyTitle: 'Dữ liệu có sẵn. Tìm đúng khoảnh khắc mới là phần khó.',
    whyLead: 'Khi video nằm rải rác ở nhiều camera, việc mở từng tệp và tua thủ công khiến một yêu cầu tìm kiếm đơn giản trở thành hàng giờ rà soát. Người tìm thường chỉ có vài dấu hiệu, không có sẵn tên video hay mốc thời gian.',
    whyLeadMore: 'SEEQ nối những dấu hiệu đó với dữ liệu đã được xử lý, đưa người xem tới các đoạn ghi hình có thể kiểm tra lại. Mỗi gợi ý vẫn cần được đối chiếu trong video gốc trước khi đưa ra kết luận.',
    whyScenarioLabel: 'MỘT TÌNH HUỐNG THƯỜNG GẶP',
    whyScenarioQuery: '“Tìm người mặc áo khoác tối màu, quần jean xanh, cầm túi mua sắm.”',
    whyScenarioPrompt: 'Trước đây, bạn phải tự lần tìm',
    whySource: 'Camera nào ghi lại hình ảnh?',
    whyClue: 'Người đó xuất hiện lúc nào?',
    whyContext: 'Đoạn video nào cần xem lại?',
    whyScenarioOutcome: 'SEEQ đưa camera, thời điểm và đoạn video liên quan về cùng một nơi để đối chiếu.',
    wallTitle: 'Tìm kiếm trên nhiều camera',
    scopeValue: 'Camera · thời gian · mô tả',
    queryLabel: 'Mô tả dấu hiệu', queryValue: 'Áo khoác tối màu, mang túi',
    previewTitle: 'Tìm kiếm trong video', previewChatTitle: 'Tìm kiếm', previewChatExample: 'Tìm người mặc áo khoác tối màu, quần jean xanh, cầm túi mua sắm',
    demoStep: 'BƯỚC', sourceCamera: 'Camera nguồn', appearanceTime: 'Thời điểm xuất hiện', relatedVideo: 'Video liên quan',
    demoProgress: 'Các bước tìm kiếm',
    demoEyebrow: 'TRẢI NGHIỆM SEEQ',
    sourceA: 'CAMERA 01', sourceB: 'CAMERA 02', sourceC: 'CAMERA 03', sourceD: 'CAMERA 04', sourceE: 'CAMERA 05', sourceF: 'CAMERA 06',
    evidenceEyebrow: 'TƯƠNG TÁC TỰ NHIÊN',
    evidenceTitle: 'Mô tả theo cách của bạn.',
    evidenceLead: 'Không cần biết tên tệp hay mã camera để bắt đầu. Gõ dấu hiệu bạn nhớ hoặc nói vào mic; SEEQ dùng câu mô tả đó làm điểm khởi đầu cho việc tìm kiếm.',
    methodTextTitle: 'Gõ điều bạn nhớ', methodTextBody: 'Dùng ngôn ngữ tự nhiên để mô tả trang phục, vật mang theo hoặc dấu hiệu quan sát được.',
    methodVoiceTitle: 'Nói thay vì gõ', methodVoiceBody: 'Ghi âm yêu cầu bằng mic; lời nói được chuyển thành câu tìm kiếm để bạn tiếp tục tra cứu.',
    sectionTitle: 'Từ câu hỏi đến video nguồn.',
    stepOne: 'Bắt đầu bằng một mô tả', stepOneBody: 'Gửi những dấu hiệu còn nhớ để SEEQ tìm trong dữ liệu video đã sẵn sàng.',
    stepTwo: 'Xem các gợi ý liên quan', stepTwoBody: 'Câu trả lời đi kèm khung hình đại diện để bạn chọn kết quả muốn xem kỹ hơn.',
    stepThree: 'Đối chiếu trong video gốc', stepThreeBody: 'Mở camera, thời điểm và đoạn phát lại để tự kiểm tra ngữ cảnh.',
    workspaceSignedIn: 'ĐANG ĐĂNG NHẬP', workspaceLive: 'Tìm kiếm',
    authHeadline: 'Tìm đúng dấu vết', authHeadlineAccent: 'trong nhiều giờ video.',
    storyChooseCamera: 'Chọn camera', storyChooseCameraHelp: 'Chọn nguồn có góc nhìn phù hợp.', storyChooseTime: 'Chọn khoảng giờ', storyChooseTimeHelp: 'Giới hạn thời gian cần rà soát.', storySearching: 'Đang phân tích yêu cầu…', storyCameraLabel: 'Camera', storyTimeLabel: 'Thời gian', storyTimePlaceholder: 'Chọn thời gian', storySelectedTime: '1 giờ qua', storyAnyTime: 'Mọi thời điểm', storyToday: 'Hôm nay', storySevenDays: '7 ngày qua', storyResultSummary: 'Đã tìm thấy khung hình phù hợp với mô tả. Bấm vào ảnh để xem chi tiết và phát lại video.', storyResultBadge: 'ĐỐI TƯỢNG', storyResultDescription: 'Áo khoác tối · quần jean xanh · cầm túi', storyDetailDescription: 'Người mặc áo khoác tối màu, quần jean xanh và cầm túi mua sắm.', storyOpenResult: 'Xem chi tiết kết quả', storyEvidenceTitle: 'Đối tượng phát hiện', storyPersonLabel: 'Mô tả đối tượng', storyScoreLabel: 'Độ khớp', storyTimeStart: 'Thời gian bắt đầu', storyTimeEnd: 'Thời gian kết thúc', storyFollowup: 'Nhập mô tả tìm kiếm khác…', storySendQuery: 'Gửi truy vấn', storyPlayVideo: 'Xem lại đoạn video', storyPauseVideo: 'Tạm dừng video',
    storyWelcomeTitle: 'Bạn đang tìm điều gì?', storyWelcomeBody: 'Mô tả người hoặc sự việc bằng những dấu hiệu bạn nhớ, như màu áo, vật mang theo hay thời gian xuất hiện.', storyAllCameras: 'Tất cả camera', storyComposerPlaceholder: 'Nhập mô tả để tìm trong video…', storyVoiceLanguage: 'Tiếng Việt', storyTimeFrom: 'Từ', storyTimeTo: 'Đến',
    capabilitiesTitle: 'Một nền tảng cho cả hành trình tra cứu video.',
    capabilitiesLead: 'SEEQ kết nối nguồn ghi hình, công cụ tìm kiếm và đoạn video để đối chiếu trong cùng một trải nghiệm.',
    capabilitySearchLabel: 'TẬP TRUNG', capabilitySearchTitle: 'Quản lý video theo từng camera',
    capabilitySearchBody: 'Đưa video vào thư viện chung, biết chúng thuộc camera nào và theo dõi khi nào dữ liệu đã sẵn sàng để tìm kiếm.',
    capabilitySearchDetail: 'Bắt đầu từ nguồn video có tổ chức.',
    capabilityScopeLabel: 'TÌM KIẾM', capabilityScopeTitle: 'Tìm từ dấu hiệu dễ nhớ',
    capabilityScopeBody: 'Mô tả đặc điểm quan sát được bằng ngôn ngữ tự nhiên, rồi thu hẹp theo camera hoặc khoảng thời gian khi cần.',
    capabilityScopeDetail: 'Không phải nhớ trước tên tệp hay mốc video.',
    capabilityEvidenceLabel: 'ĐỐI CHIẾU', capabilityEvidenceTitle: 'Trở lại đúng video nguồn',
    capabilityEvidenceBody: 'Mỗi gợi ý có khung hình đại diện, camera và thời điểm xuất hiện để bạn mở đoạn ghi hình liên quan và xem lại ngữ cảnh.',
    capabilityEvidenceDetail: 'Kết quả là điểm bắt đầu để xác minh.',
    continueTitle: 'Một lần tìm kiếm chưa phải điểm dừng.',
    continueLead: 'Nếu kết quả còn rộng, hãy bổ sung một dấu hiệu hoặc giới hạn camera và thời gian. Các phiên tìm kiếm được lưu theo tài khoản để bạn quay lại những gì đã xem khi cần.',
    continueFirstLabel: 'LƯỢT ĐẦU', continueFirst: 'Tìm người mặc áo khoác tối màu.',
    continueNextLabel: 'HỎI TIẾP', continueNext: 'Người đó mặc quần jean xanh và cầm túi mua sắm. Chỉ tìm ở Camera 02.',
    continueHistory: 'Các phiên tìm kiếm được lưu để bạn quay lại đối chiếu.',
    faqTitle: 'Câu hỏi thường gặp về SEEQ',
    faqLead: 'Những điều nên biết khi bắt đầu sử dụng và khi đánh giá kết quả tìm kiếm.',
    faqSearchQ: 'Tôi có thể tìm bằng những dấu hiệu nào?',
    faqSearchA: 'Bạn có thể mô tả các dấu hiệu nhìn thấy được như màu áo, màu quần, mũ, ba lô hoặc túi xách. SEEQ đối chiếu với thuộc tính đã trích xuất từ video; nếu một dấu hiệu không được ghi nhận, kết quả có thể thiếu đối tượng phù hợp.',
    faqScopeQ: 'Nếu không biết camera hoặc thời gian thì sao?',
    faqScopeA: 'Bạn vẫn có thể tìm trong tất cả camera và mọi thời điểm đã có dữ liệu. Nếu biết phạm vi, hãy chọn camera hoặc khoảng thời gian để thu hẹp kết quả cần xem.',
    faqCameraQ: 'Kết quả ở hai camera có chắc là cùng một người không?',
    faqCameraA: 'Không thể kết luận chỉ từ ngoại hình tương tự. Mỗi kết quả gắn với một video nguồn; hãy xem lại đoạn ghi hình và bối cảnh ở từng camera trước khi đánh giá.',
    faqScoreQ: 'Độ khớp có xác nhận đúng người không?',
    faqScoreA: 'Không. Độ khớp cho biết mức phù hợp với truy vấn trong dữ liệu hiện có, không xác nhận danh tính. Hãy mở video nguồn để kiểm tra trước khi đưa ra kết luận.',
    faqReadyQ: 'Video vừa tải lên có tìm được ngay không?',
    faqReadyA: 'Chưa chắc. Video cần được xử lý và tạo dữ liệu tìm kiếm trước. Bạn có thể xem trạng thái xử lý trong khu vực quản lý video; chỉ những video có dữ liệu phù hợp mới có thể trả về kết quả.',
    product: 'SEEQ · Tìm kiếm video theo dấu hiệu và bằng chứng',
    loginLead: 'Đăng nhập bằng tài khoản do quản trị viên cấp để tìm kiếm và kiểm tra kết quả video.',
    authFormKicker: 'TÀI KHOẢN SEEQ',
    authFeatureSearch: 'Tìm theo dấu hiệu', authFeatureScope: 'Khoanh vùng camera', authFeatureEvidence: 'Kiểm tra bằng chứng',
    email: 'Email', password: 'Mật khẩu', passwordHint: 'Ít nhất 6 ký tự',
    submitLogin: 'Đăng nhập', submitting: 'Đang xử lý…',
  },
  en: {
    navLogin: 'Sign in', language: 'Language',
    navWhy: 'The challenge', navWorkflow: 'Experience', navCapabilities: 'Platform', navFaq: 'FAQ',
    title: 'From hours of footage', titleAccent: 'to the moment you need.',
    lead: 'SEEQ is a search platform for processed camera footage. Describe the visual clues you remember, and it suggests relevant frames with their camera and appearance time so you can review the source video yourself.',
    loginCta: 'Try SEEQ', searchCta: 'Open search',
    whyTitle: 'The footage is there. Finding the right moment is the hard part.',
    whyLead: 'When recordings are spread across cameras, opening and scrubbing each file can turn a simple request into hours of review. The person searching often has only a few clues, not a filename or timestamp.',
    whyLeadMore: 'SEEQ connects those clues to processed video data and points reviewers to footage they can check. Each suggestion still needs to be verified in the original recording before drawing a conclusion.',
    whyScenarioLabel: 'A COMMON SCENARIO',
    whyScenarioQuery: '“Find a person in a dark jacket and blue jeans carrying a shopping bag.”',
    whyScenarioPrompt: 'Without search, you have to find',
    whySource: 'Which camera recorded it?',
    whyClue: 'When did the person appear?',
    whyContext: 'Which video segment can you replay?',
    whyScenarioOutcome: 'SEEQ brings the camera, time, and related video segment together for review.',
    wallTitle: 'Search across cameras',
    scopeValue: 'Camera · time · description',
    queryLabel: 'Describe visual clues', queryValue: 'Dark jacket, carrying a bag',
    previewTitle: 'Search across video', previewChatTitle: 'Search', previewChatExample: 'Find a person in a dark jacket and blue jeans carrying a shopping bag',
    demoStep: 'STEP', sourceCamera: 'Source camera', appearanceTime: 'Appearance time', relatedVideo: 'Related video',
    demoProgress: 'Search steps',
    demoEyebrow: 'EXPERIENCE SEEQ',
    sourceA: 'CAMERA 01', sourceB: 'CAMERA 02', sourceC: 'CAMERA 03', sourceD: 'CAMERA 04', sourceE: 'CAMERA 05', sourceF: 'CAMERA 06',
    evidenceEyebrow: 'NATURAL INTERACTION',
    evidenceTitle: 'Describe it your way.',
    evidenceLead: 'You do not need a filename or camera ID to begin. Type the clues you remember or say them into the microphone; SEEQ uses your description as the starting point.',
    methodTextTitle: 'Type what you remember', methodTextBody: 'Use everyday language to describe clothing, carried items, or other visible clues.',
    methodVoiceTitle: 'Speak instead of typing', methodVoiceBody: 'Record your request by microphone; your speech becomes a search query you can use to continue.',
    sectionTitle: 'From a question to the source video.',
    stepOne: 'Start with a description', stepOneBody: 'Send the clues you remember so SEEQ can search the video data that is ready.',
    stepTwo: 'Review relevant suggestions', stepTwoBody: 'The reply includes representative frames so you can choose which result to inspect.',
    stepThree: 'Check the original footage', stepThreeBody: 'Open the camera, appearance time, and replay segment to review the context yourself.',
    workspaceSignedIn: 'SIGNED IN', workspaceLive: 'Search',
    authHeadline: 'Find the right trail', authHeadlineAccent: 'across hours of video.',
    storyChooseCamera: 'Choose a camera', storyChooseCameraHelp: 'Select a source with a useful view.', storyChooseTime: 'Set a time range', storyChooseTimeHelp: 'Narrow down when to look.', storySearching: 'Analyzing your request…', storyCameraLabel: 'Camera', storyTimeLabel: 'Time', storyTimePlaceholder: 'Choose a time range', storySelectedTime: 'Past hour', storyAnyTime: 'Any time', storyToday: 'Today', storySevenDays: 'Past 7 days', storyResultSummary: 'A frame matching the description was found. Click the image for details and video replay.', storyResultBadge: 'PERSON', storyResultDescription: 'Dark jacket · blue jeans · carrying a bag', storyDetailDescription: 'A person in a dark jacket and blue jeans carrying a shopping bag.', storyOpenResult: 'View result details', storyEvidenceTitle: 'Detected object', storyPersonLabel: 'Object description', storyScoreLabel: 'Match score', storyTimeStart: 'Start time', storyTimeEnd: 'End time', storyFollowup: 'Describe another search…', storySendQuery: 'Send search query', storyPlayVideo: 'Replay video segment', storyPauseVideo: 'Pause video',
    storyWelcomeTitle: 'What are you looking for?', storyWelcomeBody: 'Describe a person or event using clues you remember, such as clothing, carried items, or when they appeared.', storyAllCameras: 'All cameras', storyComposerPlaceholder: 'Describe what to find in the video…', storyVoiceLanguage: 'English', storyTimeFrom: 'From', storyTimeTo: 'To',
    capabilitiesTitle: 'One platform for the full video search journey.',
    capabilitiesLead: 'SEEQ connects your footage, search tools, and replayable source video in one experience.',
    capabilitySearchLabel: 'ORGANIZE', capabilitySearchTitle: 'Manage footage by camera',
    capabilitySearchBody: 'Bring footage into one library, see which camera it belongs to, and track when it is ready to search.',
    capabilitySearchDetail: 'Start with an organized video source.',
    capabilityScopeLabel: 'SEARCH', capabilityScopeTitle: 'Search from familiar clues',
    capabilityScopeBody: 'Describe visible features in everyday language, then narrow by camera or time range when needed.',
    capabilityScopeDetail: 'No need to know the filename or timestamp first.',
    capabilityEvidenceLabel: 'REVIEW', capabilityEvidenceTitle: 'Return to the source recording',
    capabilityEvidenceBody: 'Each suggestion includes a representative frame, camera, and appearance time so you can open the related video segment and review its context.',
    capabilityEvidenceDetail: 'A result is a starting point for verification.',
    continueTitle: 'One search does not have to be the last.',
    continueLead: 'If results are too broad, add another clue or narrow the camera and time. Search sessions are saved to your account so you can return to what you reviewed.',
    continueFirstLabel: 'FIRST QUERY', continueFirst: 'Find a person in a dark jacket.',
    continueNextLabel: 'FOLLOW UP', continueNext: 'They wear blue jeans and carry a shopping bag. Search only Camera 02.',
    continueHistory: 'Search sessions are saved so you can revisit them for review.',
    faqTitle: 'Frequently asked questions about SEEQ',
    faqLead: 'What to know when you start using SEEQ and assess its search results.',
    faqSearchQ: 'Which visual clues can I search for?',
    faqSearchA: 'Describe visible clues such as clothing color, hats, backpacks, or handbags. SEEQ matches attributes extracted from video; if a clue was not recorded, a relevant person may be missing from the results.',
    faqScopeQ: 'What if I do not know the camera or time?',
    faqScopeA: 'You can still search across all cameras and times with available data. If you know the scope, choose a camera or time range to narrow the results you need to review.',
    faqCameraQ: 'Are similar results from two cameras the same person?',
    faqCameraA: 'You cannot conclude that from similar appearance alone. Each result belongs to a source video; review the footage and context from each camera before assessing it.',
    faqScoreQ: 'Does the match score confirm identity?',
    faqScoreA: 'No. The score indicates how well a result matches the query in the available data; it does not establish identity. Review the source video before drawing a conclusion.',
    faqReadyQ: 'Can I search a video immediately after uploading it?',
    faqReadyA: 'Not always. The video must be processed and searchable data created first. Check its processing status in the video management area; only video with suitable data can return results.',
    product: 'SEEQ · Video search by visual clues and evidence',
    loginLead: 'Sign in with an account provided by an administrator to search and review video results.',
    authFormKicker: 'SEEQ ACCOUNT',
    authFeatureSearch: 'Search visual clues', authFeatureScope: 'Narrow camera scope', authFeatureEvidence: 'Review evidence',
    email: 'Email', password: 'Password', passwordHint: 'At least 6 characters',
    submitLogin: 'Sign in', submitting: 'Working…',
  },
} as const;

type CopyKey = keyof typeof copy.vi;


const capabilities = [
  { icon: 'source', label: 'capabilitySearchLabel', title: 'capabilitySearchTitle', body: 'capabilitySearchBody', detail: 'capabilitySearchDetail' },
  { icon: 'search', label: 'capabilityScopeLabel', title: 'capabilityScopeTitle', body: 'capabilityScopeBody', detail: 'capabilityScopeDetail' },
  { icon: 'evidence', label: 'capabilityEvidenceLabel', title: 'capabilityEvidenceTitle', body: 'capabilityEvidenceBody', detail: 'capabilityEvidenceDetail' },
] as const satisfies { icon: 'source' | 'search' | 'evidence'; label: CopyKey; title: CopyKey; body: CopyKey; detail: CopyKey }[];

const frequentlyAsked = [
  { question: 'faqReadyQ', answer: 'faqReadyA' },
  { question: 'faqScopeQ', answer: 'faqScopeA' },
  { question: 'faqSearchQ', answer: 'faqSearchA' },
  { question: 'faqScoreQ', answer: 'faqScoreA' },
  { question: 'faqCameraQ', answer: 'faqCameraA' },
] as const satisfies { question: CopyKey; answer: CopyKey }[];

type CapabilityIconName = typeof capabilities[number]['icon'];

function CapabilityIcon({ name }: { name: CapabilityIconName }) {
  return <span className={`landing-capability-icon icon-${name}`} aria-hidden="true">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      {name === 'search' && <><circle cx="10.5" cy="10.5" r="6.2" /><path d="m15.1 15.1 4.4 4.4" /></>}
      {name === 'source' && <><rect x="3" y="6" width="15" height="12" rx="2" /><circle cx="10.5" cy="12" r="2.8" /><path d="m18 10 3-2v8l-3-2" /></>}
      {name === 'evidence' && <><rect x="4" y="5" width="16" height="14" rx="2" /><path d="m10 9 5 3-5 3z" /></>}
    </svg>
  </span>;
}

function LanguageFlag({ locale }: { locale: Locale }) {
  if (locale === 'vi') return <svg className="public-language-flag" viewBox="0 0 20 12" aria-hidden="true" focusable="false">
    <rect width="20" height="12" rx="1.5" fill="#DA251D" />
    <path d="m10 2.1.95 2.15 2.33.18-1.78 1.52.55 2.27L10 7l-2.05 1.22.55-2.27L6.72 4.43l2.33-.18L10 2.1Z" fill="#FFDE00" />
  </svg>;
  return <svg className="public-language-flag" viewBox="0 0 20 12" aria-hidden="true" focusable="false">
    <defs><clipPath id="english-flag-clip"><rect width="20" height="12" rx="1.5" /></clipPath></defs>
    <g clipPath="url(#english-flag-clip)">
      <path fill="#21468B" d="M0 0h20v12H0z" />
      <path stroke="#fff" strokeWidth="3.2" d="m0 0 20 12M20 0 0 12" />
      <path stroke="#C8102E" strokeWidth="1.25" d="m0 0 20 12M20 0 0 12" />
      <path stroke="#fff" strokeWidth="4" d="M10 0v12M0 6h20" />
      <path stroke="#C8102E" strokeWidth="2" d="M10 0v12M0 6h20" />
    </g>
  </svg>;
}

function LanguageSwitch() {
  const { locale, setLocale } = useI18n();
  return <div className="public-language" role="group" aria-label={copy[locale].language}>
    {(['vi', 'en'] as Locale[]).map(value => <button
      type="button"
      key={value}
      aria-pressed={locale === value}
      aria-label={value === 'vi' ? 'Tiếng Việt' : 'English'}
      title={value === 'vi' ? 'Tiếng Việt' : 'English'}
      onClick={() => setLocale(value)}
    ><LanguageFlag locale={value} /><span className="public-language-code">{value.toUpperCase()}</span></button>)}
  </div>;
}

function Brand({ showBackArrow }: { showBackArrow?: boolean }) {
  const { locale } = useI18n();
  return <a className="public-brand" href="/" onClick={event => { event.preventDefault(); navigateTo('/'); }} aria-label="SEEQ">
    {showBackArrow && <span className="public-brand-back" aria-hidden="true" title={locale === 'vi' ? 'Về trang chủ' : 'Back to homepage'}>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M19 12H5M12 19l-7-7 7-7" />
      </svg>
    </span>}
    <BrandWordmark className="public-wordmark" />
  </a>;
}

function PublicHeader({
  mode,
  session,
  themeMode,
  onThemeModeChange,
}: {
  mode?: 'login' | 'admin';
  session?: Session | null;
  themeMode?: ThemeMode;
  onThemeModeChange?: (mode: ThemeMode) => void;
}) {
  const { locale } = useI18n();
  const text = copy[locale];
  return <header className="public-header">
    <Brand showBackArrow={Boolean(mode)} />
    {!mode && <nav className="public-section-nav" aria-label={locale === 'vi' ? 'Các phần của trang' : 'Page sections'}>
      <a href="#why">{text.navWhy}</a>
      <a href="#capabilities">{text.navCapabilities}</a>
      <a href="#methods">{text.navWorkflow}</a>
      <a href="#faq">{text.navFaq}</a>
    </nav>}
    <div className="public-header-controls">
      {themeMode && onThemeModeChange && (
        <ThemeToggle value={themeMode} onChange={onThemeModeChange} icon="bulb" className="public-theme-toggle" />
      )}
      <LanguageSwitch />
    </div>
    <nav className="public-account-nav" aria-label={locale === 'vi' ? 'Tài khoản' : 'Account'}>
      {mode ? null : (
        session?.user ? (
          <a
            className="public-user-badge"
            href="/app/live"
            onClick={event => {
              event.preventDefault();
              navigateTo('/app/live');
            }}
            title={`${session.user.name} (${session.user.role === 'admin' ? (locale === 'vi' ? 'Quản trị viên' : 'Administrator') : (locale === 'vi' ? 'Nhân viên (Demo)' : 'Staff (Demo)')})`}
            aria-label={`${session.user.name} (${session.user.role === 'admin' ? 'Quản trị' : 'Nhân viên'})`}
          >
            <span className="public-user-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
                <circle cx="12" cy="7" r="4" />
              </svg>
            </span>
            <span className="public-user-name">{session.user.name}</span>
            <span className="public-user-role">{session.user.role === 'admin' ? (locale === 'vi' ? 'Quản trị' : 'Admin') : 'Demo'}</span>
          </a>
        ) : (
          <a className="public-nav-login" href="/login">{text.navLogin}</a>
        )
      )}
    </nav>
  </header>;
}

const previewScenes = [
  '/preview/road-pedestrians.png',
  '/preview/sidewalk-pedestrians.jpg',
  '/preview/plaza-walkers.webp',
  '/preview/crosswalk-traffic.webp',
  '/preview/parking-lot.jpg',
  '/preview/street-traffic.jpg',
  '/preview/zebra-crossing.jpg',
  '/preview/rain-crossing.jpg',
  '/preview/city-walkers.jpg',
  '/preview/intersection.jpg',
  '/preview/metro-platform.jpg',
  '/preview/shopping-street.webp',
];

function CameraScene({ variant }: { variant: number }) {
  return <img className={`camera-scene scene-${variant}`} src={previewScenes[variant % previewScenes.length]} alt="" aria-hidden="true" draggable="false" />;
}

function DemoCursor() {
  return <span className="story-demo-cursor" aria-hidden="true"><svg viewBox="0 0 28 34" fill="none"><path d="M3 2v25l6.7-6.4 5.3 11 4.6-2.3-5.3-10.7H24L3 2Z" fill="#fff" stroke="#17233e" strokeWidth="2" strokeLinejoin="round"/></svg></span>;
}

const highlightedFeeds = new Set([0, 2, 3, 5, 6, 8, 9]);
const chosenFeeds = [0, 3, 5, 9];
const previewStageCount = 6;
const PREVIEW_FLIGHT_MS = 1200;

function SearchWorkspacePreview({ text }: { text: (key: CopyKey) => string }) {
  const storyRef = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState(() => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 4 : 0);
  const [camerasSettled, setCamerasSettled] = useState(false);
  const [typedQuestion, setTypedQuestion] = useState('');
  const chatExample = text('previewChatExample');
  const finalPreviewVisible = phase >= 4;
  const cameras = chosenFeeds.map(index => `CAMERA ${String(index + 1).padStart(2, '0')}`);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const markers = [...storyRef.current?.querySelectorAll<HTMLElement>('[data-preview-phase]') ?? []];
    if (!markers.length) return;
    let frame = 0;
    const updatePhase = () => {
      const viewportCenter = window.innerHeight / 2;
      let active = markers[0];
      let closestDistance = Infinity;
      for (const marker of markers) {
        const bounds = marker.getBoundingClientRect();
        const distance = Math.abs((bounds.top + bounds.bottom) / 2 - viewportCenter);
        if (distance >= closestDistance) continue;
        active = marker;
        closestDistance = distance;
      }
      setPhase(Number(active.dataset.previewPhase));
    };
    const onScroll = () => {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        updatePhase();
      });
    };
    updatePhase();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setTypedQuestion(chatExample);
      return;
    }
    if (phase < 5 || !camerasSettled) {
      setTypedQuestion('');
      return;
    }
    let length = 0;
    setTypedQuestion('');
    const typingTimer = window.setInterval(() => {
      length += 1;
      setTypedQuestion(chatExample.slice(0, length));
      if (length >= chatExample.length) window.clearInterval(typingTimer);
    }, 48);
    return () => window.clearInterval(typingTimer);
  }, [phase, camerasSettled, chatExample]);

  useLayoutEffect(() => {
    if (!finalPreviewVisible) {
      setCamerasSettled(false);
      return;
    }
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setCamerasSettled(true);
      return;
    }
    const frame = storyRef.current?.querySelector<HTMLElement>('.preview-motion-frame');
    if (!frame) { setCamerasSettled(true); return; }
    const sources = [...frame.querySelectorAll<HTMLElement>('.preview-wall .wall-feed.is-picked')];
    const targets = [...frame.querySelectorAll<HTMLElement>('.preview-camera-grid .preview-feed')];
    if (sources.length !== targets.length) { setCamerasSettled(true); return; }

    setCamerasSettled(false);
    const bounds = frame.getBoundingClientRect();
    const moving = sources.map((source, index) => {
      const start = source.getBoundingClientRect();
      const end = targets[index].getBoundingClientRect();
      const tile = targets[index].cloneNode(true) as HTMLElement;
      tile.classList.add('preview-moving-feed');
      tile.setAttribute('aria-hidden', 'true');
      Object.assign(tile.style, {
        left: `${end.left - bounds.left}px`, top: `${end.top - bounds.top}px`,
        width: `${end.width}px`, height: `${end.height}px`,
        transformOrigin: 'top left',
      });
      frame.append(tile);
      const animation = tile.animate([
        { transform: `translate(${start.left - end.left}px, ${start.top - end.top}px) scale(${start.width / end.width}, ${start.height / end.height})` },
        { transform: 'translate(0, 0) scale(1)' },
      ], { duration: PREVIEW_FLIGHT_MS, easing: 'cubic-bezier(.22,.8,.2,1)', fill: 'forwards' });
      return { tile, animation };
    });
    frame.classList.add('is-flying');
    let cancelled = false;
    void Promise.all(moving.map(({ animation }) => animation.finished.catch(() => {}))).then(() => {
      if (cancelled) return;
      frame.classList.remove('is-flying');
      moving.forEach(({ tile }) => tile.remove());
      setCamerasSettled(true);
    });
    return () => {
      cancelled = true;
      frame.classList.remove('is-flying');
      moving.forEach(({ tile, animation }) => { animation.cancel(); tile.remove(); });
    };
  }, [finalPreviewVisible]);

  return <div className={`landing-preview-story preview-phase-${Math.min(phase, 4)}`} ref={storyRef}>
    <div className="landing-preview-wrap">
      <div className="preview-motion-frame">
        <div className="preview-wall" aria-hidden="true">
          <div className="preview-wall-grid">{Array.from({ length: 12 }, (_, index) => <div className={`wall-feed ${highlightedFeeds.has(index) ? 'is-highlighted' : ''} ${chosenFeeds.includes(index) ? 'is-picked' : ''}`} key={index}>
            <CameraScene variant={index} /><span className="wall-feed-label">CAMERA {String(index + 1).padStart(2, '0')}</span>
          </div>)}</div>
        </div>
        <section className="landing-preview" aria-label={text('previewTitle')} aria-hidden={phase < 4}>
      <div className="preview-content">
        <div className="preview-video-area">
          <div className="preview-camera-grid">{cameras.map((camera, index) => <div className={`preview-feed ${index === 0 ? 'is-selected' : ''}`} key={camera}>
            <CameraScene variant={chosenFeeds[index]} />
            <span className="preview-feed-name">{camera}</span>
            <span className="preview-feed-time">{index === 0 ? '14:07:02' : '14:06:48'}</span>
          </div>)}</div>
        </div>
        <aside className="preview-chat" aria-label={text('previewChatTitle')}>
          <div className="preview-chat-composer">
            <span className={`preview-chat-typed${typedQuestion ? ' has-content' : ''}`} role="textbox" aria-readonly="true" aria-label={text('queryLabel')}>
              {typedQuestion || text('storyComposerPlaceholder')}{typedQuestion && <i aria-hidden="true" />}
            </span>
            <span className="preview-chat-mic" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" x2="12" y1="19" y2="22" />
              </svg>
            </span>
            <span className="preview-chat-send" aria-hidden="true">↑</span>
          </div>
        </aside>
      </div>
        </section>
      </div>
    </div>
    <div className="landing-preview-triggers" aria-hidden="true">{Array.from({ length: previewStageCount }, (_, index) => <div className={`landing-preview-trigger ${index === 3 ? 'is-four-focus' : ''}`} data-preview-phase={index} key={index} />)}</div>
  </div>;
}

function SearchInputMethods({ text }: { text: (key: CopyKey) => string }) {
  const [activeMethod, setActiveMethod] = useState(0);
  const [isVisible, setIsVisible] = useState(false);
  const [typedCharacters, setTypedCharacters] = useState(0);
  const methodPinRef = useRef<HTMLDivElement>(null);
  const methodKeys = ['methodTextTitle', 'methodVoiceTitle'] as const;
  const query = text('previewChatExample');

  useEffect(() => {
    if (!methodPinRef.current) return;
    const observer = new IntersectionObserver(([entry]) => setIsVisible(entry.isIntersecting), { threshold: 0.25 });
    observer.observe(methodPinRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!isVisible) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setTypedCharacters(query.length);
      return;
    }
    setTypedCharacters(0);
    let count = 0;
    const timer = window.setInterval(() => {
      count += 1;
      setTypedCharacters(count);
      if (count >= query.length) window.clearInterval(timer);
    }, activeMethod === 0 ? 45 : 85);
    return () => window.clearInterval(timer);
  }, [activeMethod, isVisible, query]);

  useEffect(() => {
    const markers = [...methodPinRef.current?.parentElement?.querySelectorAll<HTMLElement>('[data-method-scene]') ?? []];
    if (!markers.length) return;
    let frame = 0;
    const updateMethod = () => {
      const viewportCenter = window.innerHeight / 2;
      const distance = (element: HTMLElement) => {
        const bounds = element.getBoundingClientRect();
        return Math.abs((bounds.top + bounds.bottom) / 2 - viewportCenter);
      };
      const active = markers.reduce((closest, marker) => distance(marker) < distance(closest) ? marker : closest);
      setActiveMethod(Number(active.dataset.methodScene));
    };
    const onScroll = () => {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        updateMethod();
      });
    };
    updateMethod();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  function selectMethod(index: number) {
    document.getElementById(`landing-method-trigger-${index}`)?.scrollIntoView({
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'center',
    });
  }

  return <section className="landing-methods" id="methods" aria-labelledby="landing-methods-title">
    <div className="landing-story-pin" ref={methodPinRef}>
      <div className="landing-story-copy">
        <p className="landing-section-kicker">{text('evidenceEyebrow')}</p>
        <h2 id="landing-methods-title">{text('evidenceTitle')}</h2>
        <p className="landing-methods-lead">{text('evidenceLead')}</p>
        <nav className="story-step-list" aria-label={text('evidenceEyebrow')}>
          {methodKeys.map((key, index) => <button type="button" className="story-step" key={key} aria-current={activeMethod === index ? 'step' : undefined} onClick={() => selectMethod(index)}>
            <span className="flow-step-index">0{index + 1}</span>
            <span className="story-step-content"><strong>{text(key)}</strong><span>{text(index === 0 ? 'methodTextBody' : 'methodVoiceBody')}</span></span>
          </button>)}
        </nav>
      </div>
      <div className="landing-story-stage">
        <div className="story-stage-body">
          <div className={`story-workspace method-workspace ${activeMethod === 1 ? 'is-voice' : ''}`}>
            <section className="story-live-view" aria-label={text('wallTitle')}>
              <div className="story-live-grid">{[0, 5, 6, 9].map((variant, index) => <div className="story-live-camera" key={variant}>
                <CameraScene variant={variant}/><span className="story-live-camera-name">{text((`source${'ABCD'[index]}`) as CopyKey)}</span>
              </div>)}</div>
            </section>
            <aside className="story-search-panel method-search-panel" aria-label={text('previewChatTitle')}>
              <div className="story-search-controls">
                <div className="story-search-composer has-query">
                  <span role="textbox" aria-readonly="true" aria-label={text('queryLabel')}>{query.slice(0, typedCharacters)}{typedCharacters < query.length && <i aria-hidden="true"/>}</span>
                  <small className="method-screen-language">{text('storyVoiceLanguage')}</small>
                  {activeMethod === 1 && <span className="landing-method-wave method-composer-wave" aria-hidden="true"><b/><b/><b/><b/><b/><b/><b/><b/><b/></span>}
                  <svg className="story-mic-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5.5 10.5a6.5 6.5 0 0 0 13 0M12 17v4m-4 0h8"/></svg>
                  <button type="button" aria-label={text('storySendQuery')} disabled>↑</button>
                </div>
              </div>
            </aside>
          </div>
          <div className="story-stage-progress" aria-hidden="true">{methodKeys.map((key, index) => <span key={key} className={index <= activeMethod ? 'is-complete' : ''}/>)}</div>
        </div>
      </div>
    </div>
    <div className="landing-story-triggers" aria-hidden="true">{methodKeys.map((key, index) => <div className="landing-story-trigger" data-method-scene={index} id={`landing-method-trigger-${index}`} key={key}/>)}</div>
  </section>;
}

function ScrollGuidedDemo({ text }: { text: (key: CopyKey) => string }) {
  const [activeScene, setActiveScene] = useState(0);
  const [scrollScene, setScrollScene] = useState(0);
  const [cursorTransition, setCursorTransition] = useState<'send' | 'result' | null>(null);
  const activeStep = activeScene < 3 ? 0 : activeScene < 5 ? 1 : 2;
  const steps = ['stepOne', 'stepTwo', 'stepThree'] as const;
  const stepScenes = [0, 3, 5];
  const scenes = [0, 3, 4, 5, 6] as const;
  const cameras = ['sourceA', 'sourceB', 'sourceC', 'sourceD'] as const;
  const query = text('previewChatExample');

  useEffect(() => {
    const click = activeScene === 0 && scrollScene === 3 ? 'send'
      : activeScene === 4 && scrollScene === 5 ? 'result' : null;
    if (!click || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setCursorTransition(null);
      setActiveScene(scrollScene);
      return;
    }
    setCursorTransition(click);
    const timer = window.setTimeout(() => {
      setActiveScene(scrollScene);
      setCursorTransition(null);
    }, 520);
    return () => window.clearTimeout(timer);
  }, [scrollScene]);

  useEffect(() => {
    const elements = [...document.querySelectorAll<HTMLElement>('[data-scroll-demo-scene]')];
    if (!elements.length) return;
    let frame = 0;
    const updateScene = () => {
      const viewportCenter = window.innerHeight / 2;
      const distance = (element: HTMLElement) => {
        const bounds = element.getBoundingClientRect();
        return Math.abs((bounds.top + bounds.bottom) / 2 - viewportCenter);
      };
      const active = elements.reduce((closest, element) => distance(element) < distance(closest) ? element : closest);
      setScrollScene(Number(active.dataset.scrollDemoScene));
    };
    const onScroll = () => {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        updateScene();
      });
    };
    updateScene();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  function selectScene(index: number) {
    document.getElementById(`landing-demo-trigger-${index}`)?.scrollIntoView({
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'center',
    });
  }

  return <section className="landing-flow" id="workflow" aria-labelledby="landing-flow-title">
    <div className="landing-story-pin">
      <div className="landing-story-copy">
        <p className="landing-section-kicker">{text('demoEyebrow')}</p>
        <h2 id="landing-flow-title">{text('sectionTitle')}</h2>
        <nav className="story-step-list" aria-label={text('demoProgress')}>
          {steps.map((step, index) => <button type="button" className="story-step" key={step} aria-current={activeStep === index ? 'step' : undefined} onClick={() => selectScene(stepScenes[index])}>
            <span className="flow-step-index">0{index + 1}</span>
            <span className="story-step-content"><strong>{text(step)}</strong><span>{text((`${step}Body`) as CopyKey)}</span></span>
          </button>)}
        </nav>
      </div>
      <div className="landing-story-stage">
        <div className="story-stage-sticky">
          <div className="story-stage-body">
            <div className="story-workspace">
              <div className={`story-workspace-layout story-scene-${activeScene}`}>
                <section className="story-live-view" aria-label={text('wallTitle')}>
                  <div className="story-live-grid">{cameras.map((camera, index) => <div className="story-live-camera" key={camera}>
                    <CameraScene variant={index === 1 ? 5 : index}/>
                    <span className="story-live-camera-name">{text(camera)}</span>
                    <span className="story-live-camera-time">00:27</span>
                  </div>)}</div>
                </section>
                <aside className="story-search-panel" aria-label={text('previewChatTitle')}>
                  <div className="story-search-stream" key={activeScene}>
                    {activeScene >= 3 && <>
                        <div className="story-query-message"><span>{text('previewChatExample')}</span><small>{text('storyAllCameras')}</small></div>
                        {activeScene === 3
                          ? <div className="story-results-message"><strong className="story-agent-label">SEEQ AI Agent</strong><div className="story-searching-message"><i/><span>{text('storySearching')}</span></div></div>
                          : <div className="story-results-message"><strong className="story-agent-label">SEEQ AI Agent</strong><p>{text('storyResultSummary')}</p><small className="story-results-heading">{text('storyOpenResult')} ↓</small><button type="button" className="story-result-card" aria-label={text('storyOpenResult')} onClick={() => selectScene(5)}>
                            <span className="story-result-thumb"><CameraScene variant={5}/><span>{text('storyResultBadge')}</span></span>
                            <span className="story-result-copy"><strong>{text('storyResultDescription')}</strong><span>{text('sourceB')}</span><small>{text('storyOpenResult')} ↗</small></span>
                            {cursorTransition === 'result' && <DemoCursor />}
                          </button></div>}
                      </>}
                  </div>
                  <div className="story-search-controls">
                    <div className={`story-search-composer ${activeScene === 3 ? 'is-searching' : ''} ${activeScene >= 3 ? 'is-empty' : 'has-query'}`}>
                      <span>{activeScene >= 3 ? text('storyFollowup') : query}</span>
                      <svg className="story-mic-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5.5 10.5a6.5 6.5 0 0 0 13 0M12 17v4m-4 0h8"/></svg>
                      <button type="button" aria-label={text(activeScene === 3 ? 'storySearching' : 'storySendQuery')} disabled={activeScene >= 3} onClick={() => selectScene(3)}>{activeScene === 3 ? <i/> : '↑'}{cursorTransition === 'send' && <DemoCursor />}</button>
                    </div>
                  </div>
                </aside>
                {activeScene >= 5 && <div className="story-evidence-overlay" aria-label={text('storyEvidenceTitle')}>
                  <article className={`story-evidence-modal ${activeScene === 6 ? 'is-playing' : ''}`}>
                    <header><div><small>{activeScene === 6 ? text('storyPlayVideo') : text('storyEvidenceTitle')}</small><strong>{text('sourceB')}</strong></div><span aria-hidden="true">×</span></header>
                    <div className="story-evidence-content">
                      <div className="story-evidence-player"><CameraScene variant={5}/>{activeScene === 6 && <div className="story-player-controls"><button type="button" aria-label={text('storyPauseVideo')} onClick={() => selectScene(5)}>Ⅱ</button><span>00:27 / 02:06</span><i><em/></i></div>}</div>
                      <aside className="story-evidence-details">
                        <small>{text('storyPersonLabel')}</small><strong>{text('storyDetailDescription')}</strong>
                        <div><small>{text('sourceCamera')}</small><b>{text('sourceB')}</b></div>
                        <div><small>{text('storyTimeStart')}</small><b>00:27</b></div>
                        <div><small>{text('storyTimeEnd')}</small><b>02:06</b></div>
                        <div><small>{text('storyScoreLabel')}</small><b>87%</b></div>
                        <button type="button" className="story-replay-button" onClick={() => selectScene(6)}>{text('storyPlayVideo')} ↗</button>
                      </aside>
                    </div>
                  </article>
                </div>}
              </div>
            </div>
            <div className="story-stage-progress" aria-hidden="true">{steps.map((step, index) => <span key={step} className={index <= activeStep ? 'is-complete' : ''} />)}</div>
          </div>
        </div>
      </div>
    </div>
    <div className="landing-story-triggers" aria-hidden="true">{scenes.map((scene, index) => <div className={`landing-story-trigger ${index === scenes.length - 1 ? 'is-final' : ''}`} data-scroll-demo-scene={scene} id={`landing-demo-trigger-${scene}`} key={scene} />)}</div>
  </section>;
}

export function LandingPage({
  session,
  themeMode,
  onThemeModeChange,
}: {
  session?: Session | null;
  themeMode?: ThemeMode;
  onThemeModeChange?: (mode: ThemeMode) => void;
} = {}) {
  const { locale } = useI18n();
  const messages = copy[locale];
  const text = (key: CopyKey) => messages[key];
  const searchUrl = session?.user ? '/app/live' : '/login';
  const searchLabel = text(session?.user ? 'searchCta' : 'loginCta');

  return <main className="public-page">
    <PublicHeader session={session} themeMode={themeMode} onThemeModeChange={onThemeModeChange} />
    <section className="landing-hero">
      <div className="landing-copy">
        <h1>{text('title')} <span>{text('titleAccent')}</span></h1>
        <p className="landing-lead">{text('lead')}</p>
        <div className="landing-hero-actions">
          <a className="landing-action-primary" href={searchUrl}>{searchLabel}</a>
        </div>
      </div>
      <SearchWorkspacePreview text={text} />
    </section>
    <section className="landing-why" id="why" aria-labelledby="landing-why-title">
      <div className="landing-why-intro">
        <h2 id="landing-why-title">{text('whyTitle')}</h2>
        <p>{text('whyLead')}</p>
        <p>{text('whyLeadMore')}</p>
      </div>
      <aside className="landing-why-scenario" aria-label={text('whyScenarioLabel')}>
        <span className="landing-why-scenario-label">{text('whyScenarioLabel')}</span>
        <blockquote>{text('whyScenarioQuery')}</blockquote>
        <p className="landing-why-scenario-prompt">{text('whyScenarioPrompt')}</p>
        <ul>
          <li>{text('whySource')}</li>
          <li>{text('whyClue')}</li>
          <li>{text('whyContext')}</li>
        </ul>
        <p className="landing-why-scenario-outcome">{text('whyScenarioOutcome')}</p>
      </aside>
    </section>
    <section className="landing-capabilities" id="capabilities" aria-labelledby="landing-capabilities-title">
      <header className="landing-section-heading">
        <h2 id="landing-capabilities-title">{text('capabilitiesTitle')}</h2>
        <p>{text('capabilitiesLead')}</p>
      </header>
      <div className="landing-capability-list">
        {capabilities.map((item, index) => <article className="landing-capability" key={item.label}>
          <span className="landing-capability-index" aria-hidden="true">0{index + 1}</span>
          <div className="landing-capability-heading">
            <div className="landing-capability-meta"><CapabilityIcon name={item.icon} /><span>{text(item.label)}</span></div>
            <h3>{text(item.title)}</h3>
          </div>
          <div className="landing-capability-copy"><p>{text(item.body)}</p><strong>{text(item.detail)}</strong></div>
        </article>)}
      </div>
    </section>
    <SearchInputMethods text={text} />
    <ScrollGuidedDemo text={text} />
    <section className="landing-continue" aria-labelledby="landing-continue-title">
      <div className="landing-continue-copy">
        <h2 id="landing-continue-title">{text('continueTitle')}</h2>
        <p>{text('continueLead')}</p>
      </div>
      <div className="landing-continue-example">
        <div><span>{text('continueFirstLabel')}</span><p>{text('continueFirst')}</p></div>
        <div><span>{text('continueNextLabel')}</span><p>{text('continueNext')}</p></div>
        <p className="landing-continue-history">{text('continueHistory')}</p>
      </div>
    </section>
    <section className="landing-faq" id="faq" aria-labelledby="landing-faq-title">
      <div className="landing-faq-intro">
        <h2 id="landing-faq-title">{text('faqTitle')}</h2>
        <p>{text('faqLead')}</p>
      </div>
      <div className="landing-faq-list">
        {frequentlyAsked.map(item => <details key={item.question}>
          <summary>{text(item.question)}</summary>
          <p>{text(item.answer)}</p>
        </details>)}
      </div>
    </section>
    <footer className="public-footer"><Brand /><span>{text('product')}</span></footer>
  </main>;
}

export function AuthPage({
  role,
  themeMode,
  onThemeModeChange,
}: {
  role: Account['role'];
  themeMode?: ThemeMode;
  onThemeModeChange?: (mode: ThemeMode) => void;
}) {
  const { locale } = useI18n();
  const messages = copy[locale];
  const text = (key: CopyKey) => messages[key];
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setNotice(''); setFailed(false); setBusy(true);
    try {
      await signIn(email, password, role);
      window.location.replace('/app/live');
    } catch (problem) {
      setFailed(true);
      setNotice(problem instanceof ApiError && problem.code === 'invalid_credentials'
        ? (locale === 'vi' ? 'Thông tin đăng nhập không đúng hoặc tài khoản chưa được cấp quyền.' : 'The credentials are incorrect or this account is not authorized for this sign-in page.')
        : problem instanceof ApiError && problem.code === 'login_rate_limited'
          ? (locale === 'vi' ? 'Đã có quá nhiều lần đăng nhập. Vui lòng thử lại sau.' : 'Too many sign-in attempts. Please try again later.')
        : problem instanceof Error ? problem.message : String(problem));
    } finally { setBusy(false); }
  }

  const [filledNotice, setFilledNotice] = useState(false);
  const fillDemoAccount = () => {
    setEmail('demo@camsearch.vn');
    setPassword('Demo@2026');
    setNotice('');
    setFailed(false);
    setFilledNotice(true);
    setTimeout(() => setFilledNotice(false), 2500);
  };

  return <main className="auth-page">
    <PublicHeader mode={role === 'admin' ? 'admin' : 'login'} themeMode={themeMode} onThemeModeChange={onThemeModeChange} />
    <div className="auth-layout">
      <section className="auth-context">
        <h1>{text('authHeadline')} <span>{text('authHeadlineAccent')}</span></h1>
        <p>{role === 'admin' ? (locale === 'vi' ? 'Khu vực dành cho quản trị và điều tra. Đăng nhập bằng tài khoản đã được cấp quyền.' : 'For administrators and investigators with an authorized account.') : text('loginLead')}</p>
        <ul className="auth-context-features">
          <li>{text('authFeatureSearch')}</li>
          <li>{text('authFeatureScope')}</li>
          <li>{text('authFeatureEvidence')}</li>
        </ul>
      </section>
      <div className="auth-side-stack">
        <section className="auth-form-panel" aria-labelledby="auth-title">
          <div className="auth-form-heading"><span className="auth-form-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><path d="M12 3 5 6v5c0 4.4 2.8 8.1 7 10 4.2-1.9 7-5.6 7-10V6l-7-3Z"/><path d="m9 12 2 2 4-4"/></svg></span><div><span className="auth-form-kicker">{role === 'admin' ? (locale === 'vi' ? 'KHU VỰC QUẢN TRỊ' : 'ADMIN AREA') : text('authFormKicker')}</span><h2 id="auth-title">{role === 'admin' ? (locale === 'vi' ? 'Đăng nhập quản trị' : 'Administrator sign in') : (locale === 'vi' ? 'Đăng nhập nhân viên' : 'Staff sign in')}</h2></div></div>
          <form onSubmit={submit}>
            <label className="auth-field"><span>{text('email')}</span><input type="email" autoComplete="email" maxLength={254} value={email} onChange={event => setEmail(event.target.value)} required /></label>
            <label className="auth-field"><span>{text('password')}</span><input type="password" autoComplete="current-password" minLength={6} maxLength={128} value={password} onChange={event => setPassword(event.target.value)} required /></label>
            <button className="auth-submit" type="submit" disabled={busy}>{busy ? text('submitting') : text('submitLogin')}</button>
            {role !== 'admin' && (
              <div className="auth-demo-helper">
                <button
                  type="button"
                  className="auth-demo-fill-btn"
                  onClick={fillDemoAccount}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" />
                  </svg>
                  <span>
                    {filledNotice
                      ? (locale === 'vi' ? '✓ Đã điền thông tin test!' : '✓ Demo credentials filled!')
                      : (locale === 'vi' ? 'Điền tài khoản demo' : 'Fill demo account')}
                  </span>
                </button>
                <div
                  className="auth-demo-credentials"
                  onClick={fillDemoAccount}
                  title={locale === 'vi' ? 'Bấm để tự điền thông tin' : 'Click to autofill'}
                  role="button"
                  tabIndex={0}
                  onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fillDemoAccount(); } }}
                >
                  <span>{locale === 'vi' ? 'Tài khoản dùng thử:' : 'Demo account:'}</span>
                  <code>demo@camsearch.vn / Demo@2026</code>
                </div>
              </div>
            )}
            {notice && <p className="auth-notice" role={failed ? 'alert' : 'status'}>{notice}</p>}
          </form>
        </section>
        {role === 'admin' && <div className="auth-role-link"><a href="/login">{locale === 'vi' ? 'Đăng nhập nhân viên →' : 'Staff sign in →'}</a></div>}
      </div>
    </div>
  </main>;
}
