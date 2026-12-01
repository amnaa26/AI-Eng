/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        cream: '#FBF7F1',
        paper: '#FFFDF9',
        ink: '#2E2A3B',
        muted: '#6F6A7D',
        accent: {
          DEFAULT: '#6A5ACD',
          hover: '#5A4BB8',
        },
        pastel: {
          mint: '#CFEFE4',
          lavender: '#E3DDF7',
          peach: '#FCDCCB',
          butter: '#FBEFC3',
          sky: '#D8E8F8',
          rose: '#F8D4DC',
        },
        verdict: {
          goodText: '#17503F',
          borderlineText: '#6B4E00',
          failingText: '#8A1F3A',
        },
      },
      fontFamily: {
        sans: [
          '"DM Sans"',
          'ui-sans-serif',
          'system-ui',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'sans-serif',
        ],
        display: [
          '"Nunito"',
          '"DM Sans"',
          'ui-sans-serif',
          'system-ui',
          'sans-serif',
        ],
        mono: [
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Monaco',
          'Consolas',
          'monospace',
        ],
      },
      boxShadow: {
        soft: '0 4px 20px -2px rgba(46, 42, 59, 0.06), 0 1px 4px rgba(46, 42, 59, 0.04)',
        'soft-lg': '0 10px 32px -6px rgba(46, 42, 59, 0.08), 0 2px 8px rgba(46, 42, 59, 0.04)',
        'soft-lift': '0 10px 24px -6px rgba(46, 42, 59, 0.10), 0 2px 6px rgba(46, 42, 59, 0.05)',
      },
      keyframes: {
        'fade-in-up': {
          '0%': { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        'slide-in-right': {
          '0%': { opacity: '0', transform: 'translateX(14px)' },
          '100%': { opacity: '1', transform: 'translateX(0)' },
        },
        'soft-pulse': {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0.55' },
        },
      },
      animation: {
        'fade-in-up': 'fade-in-up 220ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'slide-in-right': 'slide-in-right 200ms cubic-bezier(0.22, 1, 0.36, 1) both',
        'soft-pulse': 'soft-pulse 1.8s ease-in-out infinite',
      },
    },
  },
  plugins: [],
};
