import { Component } from 'react';

export default class ErrorBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="auth-page">
          <div className="auth-card stack">
            <h1>Something went wrong</h1>
            <p className="engine-badge__warn small">{String(this.state.error.message)}</p>
            <button type="button" className="btn primary" onClick={() => window.location.reload()}>
              Reload page
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
