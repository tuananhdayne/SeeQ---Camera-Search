import BrandMark from './BrandMark';

export default function BrandWordmark({ className = '' }: { className?: string }) {
  return <span className={`seeq-wordmark ${className}`} aria-hidden="true">SEE<BrandMark /></span>;
}
