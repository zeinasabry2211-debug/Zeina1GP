import { Routes, Route, Navigate } from 'react-router-dom';
import Login from './pages/Login.jsx';
import TeacherDashboard from './pages/teacher/TeacherDashboard.jsx';
import StudentPortal from './pages/student/StudentPortal.jsx';
import StudentResult from './pages/student/StudentResult.jsx';
import ProtectedRoute from './components/ProtectedRoute.jsx';

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        path="/teacher"
        element={
          <ProtectedRoute roles={['teacher']}>
            <TeacherDashboard />
          </ProtectedRoute>
        }
      />
      <Route
        path="/student"
        element={
          <ProtectedRoute roles={['student']}>
            <StudentPortal />
          </ProtectedRoute>
        }
      />
      <Route
        path="/student/result/:submissionId"
        element={
          <ProtectedRoute roles={['student']}>
            <StudentResult />
          </ProtectedRoute>
        }
      />
      <Route path="/" element={<Navigate to="/login" replace />} />
      <Route path="*" element={<Navigate to="/login" replace />} />
    </Routes>
  );
}
