import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Fine-Tuning Dashboard',
  description: 'Compare frozen backbone, LoRA and full fine-tuning runs tracked in MLflow.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}